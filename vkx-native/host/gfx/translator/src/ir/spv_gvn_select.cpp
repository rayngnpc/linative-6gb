// Steps 8, 8.5, 8b, and 9: Linear block fusion, structured diamond fusion, f32 flush sharing, and DCE
// (delegating Steps 8a and 8a2 to spv_gvn_select_observed.cpp and spv_gvn_select_flatten.cpp).
#include "spv_opt_internal.h"

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xlat::ir::spv_opt {

void gvn_fuse_blocks_and_simplify_selects(spv::Module& m, GvnModuleInfo& info) {
    const uint32_t glsl_ext_id = info.glsl_ext_id;
    const uint32_t bound = info.bound;
    uint32_t& cur_bound = info.cur_bound;
    const auto& int_ty_words = info.int_ty_words;
    const auto& ty_kind = info.ty_kind;
    const auto& ty_bits = info.ty_bits;
    const auto& id_type = info.id_type;
    const auto& is_f32_const = info.is_f32_const;
    const auto& f32_const_bits = info.f32_const_bits;
    auto& deco_bits = info.deco_bits;
    auto strip_removed_meta = [&](const std::vector<uint8_t>& dropped_ids) {
        spv_opt::strip_removed_meta(m, dropped_ids);
    };

    // 8. Linear basic-block fusion (fuse `OpBranch L2; OpLabel L2` when L2 has 1 pred, no phis, no merge/header).
    {
        struct InstRec {
            size_t off;
            uint32_t wc;
            uint16_t op;
            uint32_t block;
        };
        std::vector<InstRec> insts;
        insts.reserve(m.code.size() / 4);
        std::vector<uint32_t> pred_cnt(cur_bound, 0);
        std::vector<uint8_t> prot_lbl(cur_bound, 0);
        uint32_t cur_blk = 0;
        bool next_is_entry = false;
        for (size_t i = 0; i < m.code.size();) {
            const uint32_t wc = m.code[i] >> 16;
            const uint16_t op = uint16_t(m.code[i] & 0xffff);
            if (!wc || i + wc > m.code.size())
                break;
            if (op == spv::OpFunction) {
                cur_blk = 0;
                next_is_entry = true;
            } else if (op == spv::OpFunctionEnd) {
                cur_blk = 0;
                next_is_entry = false;
            } else if (op == spv::OpLabel && wc >= 2) {
                cur_blk = m.code[i + 1];
                if (next_is_entry && cur_blk < cur_bound)
                    prot_lbl[cur_blk] = 1;
                next_is_entry = false;
            }
            insts.push_back({i, wc, op, cur_blk});
            if (op == spv::OpBranch && wc >= 2 && m.code[i + 1] < cur_bound) {
                pred_cnt[m.code[i + 1]]++;
            } else if (op == spv::OpBranchConditional && wc >= 4) {
                if (m.code[i + 2] < cur_bound)
                    pred_cnt[m.code[i + 2]]++;
                if (m.code[i + 3] < cur_bound)
                    pred_cnt[m.code[i + 3]]++;
            } else if (op == spv::OpSwitch && wc >= 3) {
                if (m.code[i + 2] < cur_bound)
                    pred_cnt[m.code[i + 2]]++;
                const uint32_t sel = m.code[i + 1];
                const uint32_t sel_ty = sel < id_type.size() ? id_type[sel] : 0u;
                const uint32_t lit_w = sel_ty < bound ? int_ty_words[sel_ty] : 1u;
                const uint32_t step = lit_w + 1u;
                for (uint32_t k = 3u + lit_w; k < wc; k += step) {
                    if (m.code[i + k] < cur_bound)
                        pred_cnt[m.code[i + k]]++;
                }
            } else if (op == spv::OpSelectionMerge && wc >= 2) {
                if (cur_blk < cur_bound)
                    prot_lbl[cur_blk] = 1;
                if (m.code[i + 1] < cur_bound)
                    prot_lbl[m.code[i + 1]] = 1;
            } else if (op == spv::OpLoopMerge && wc >= 3) {
                if (cur_blk < cur_bound)
                    prot_lbl[cur_blk] = 1;
                if (m.code[i + 1] < cur_bound)
                    prot_lbl[m.code[i + 1]] = 1;
                if (m.code[i + 2] < cur_bound)
                    prot_lbl[m.code[i + 2]] = 1;
            }
            i += wc;
        }

        std::vector<uint8_t> drop_ix(insts.size(), 0);
        std::vector<uint8_t> drop_id(cur_bound, 0);
        std::vector<uint32_t> lbl_alias(cur_bound, 0);
        auto resolve_lbl = [&](uint32_t id) -> uint32_t {
            if (id >= cur_bound || !lbl_alias[id])
                return id;
            uint32_t r = id;
            while (r < cur_bound && lbl_alias[r])
                r = lbl_alias[r];
            while (id < cur_bound && lbl_alias[id] && lbl_alias[id] != r) {
                const uint32_t nxt = lbl_alias[id];
                lbl_alias[id] = r;
                id = nxt;
            }
            return r;
        };
        bool fused_any = false;
        for (size_t j = 1; j + 1 < insts.size(); j++) {
            const InstRec& cur = insts[j];
            const InstRec& prev = insts[j - 1];
            if (cur.op != spv::OpLabel || prev.op != spv::OpBranch)
                continue;
            const uint32_t l2 = m.code[cur.off + 1];
            const uint32_t l1 = prev.block;
            if (l2 >= cur_bound || l1 >= cur_bound || !l1 || m.code[prev.off + 1] != l2)
                continue;
            if (pred_cnt[l2] != 1 || prot_lbl[l2] || prot_lbl[l1] || deco_bits[l2])
                continue;
            if (insts[j + 1].op == spv::OpPhi)
                continue;
            drop_ix[j - 1] = 1;
            drop_ix[j] = 1;
            drop_id[l2] = 1;
            lbl_alias[l2] = resolve_lbl(l1);
            fused_any = true;
        }
        if (fused_any) {
            std::vector<uint32_t> new_code;
            new_code.reserve(m.code.size());
            for (size_t j = 0; j < insts.size(); j++) {
                if (drop_ix[j])
                    continue;
                const InstRec& ir = insts[j];
                const size_t dst = new_code.size();
                new_code.insert(new_code.end(), m.code.begin() + ptrdiff_t(ir.off),
                                m.code.begin() + ptrdiff_t(ir.off + ir.wc));
                if (ir.op == spv::OpPhi) {
                    for (uint32_t k = 4; k < ir.wc; k += 2) {
                        const uint32_t lb = new_code[dst + k];
                        if (lb < cur_bound && lbl_alias[lb])
                            new_code[dst + k] = resolve_lbl(lb);
                    }
                }
            }
            m.code = std::move(new_code);
            strip_removed_meta(drop_id);
        }
    }

    // 8.5. Same-condition structured diamond fusion:
    //      Fuse consecutive structured diamonds `if (C) T1 else F1 -> M1; if (C) T2 else F2 -> M2` into
    //      `if (C) { T1; T2 } else { F1; F2 } -> M2` with zero instruction duplication when `M1`'s body can be
    //      cleanly partitioned into pure/immutable ops hoisted to `B0` (before `if (C)`) and sunk to `M2` (after
    //      `M2`'s Phis). Collapses chains of per-load guard diamonds (e.g. `sbuf_guarded_words` sharing `g.ok`)
    //      into a single uniform branch so SM120 issues back-to-back wide loads and CSEs slow-path limit math.
    {
        const uint32_t fb_bound = m.bound;
        std::vector<uint8_t> immut_var(fb_bound, 0);
        std::vector<uint8_t> is_helper_var(fb_bound, 0);
        for (size_t i = 0; i < m.annots.size();) {
            const uint32_t wc = m.annots[i] >> 16, op = m.annots[i] & 0xffff;
            if (!wc || i + wc > m.annots.size())
                break;
            if (op == spv::OpDecorate && wc >= 4 && m.annots[i + 2] == spv::DecBuiltIn &&
                m.annots[i + 3] == BuiltInHelperInvocation && m.annots[i + 1] < fb_bound)
                is_helper_var[m.annots[i + 1]] = 1;
            i += wc;
        }
        for (size_t i = 0; i < m.globals.size();) {
            const uint32_t wc = m.globals[i] >> 16, op = m.globals[i] & 0xffff;
            if (!wc || i + wc > m.globals.size())
                break;
            if (op == spv::OpVariable && wc >= 4 && m.globals[i + 2] < fb_bound) {
                const uint32_t vid = m.globals[i + 2], sc = m.globals[i + 3];
                if (sc == spv::PushConstant || sc == spv::UniformConstant || (sc == spv::Input && !is_helper_var[vid]))
                    immut_var[vid] = 1;
            }
            i += wc;
        }
        std::vector<uint32_t> ptr_root(fb_bound, 0);
        for (uint32_t id = 1; id < fb_bound; id++)
            if (immut_var[id])
                ptr_root[id] = id;
        for (size_t i = 0; i < m.code.size();) {
            const uint32_t wc = m.code[i] >> 16, op = m.code[i] & 0xffff;
            if (!wc || i + wc > m.code.size())
                break;
            if ((op == spv::OpAccessChain || op == OpInBoundsAccessChain) && wc >= 4 && m.code[i + 2] < fb_bound &&
                m.code[i + 3] < fb_bound && ptr_root[m.code[i + 3]])
                ptr_root[m.code[i + 2]] = ptr_root[m.code[i + 3]];
            i += wc;
        }

        const std::vector<FnSpan> funcs85 = collect_spv_funcs(m.code);
        std::vector<int32_t> blk_of85(fb_bound, -1);
        std::vector<uint8_t> drop_lbl85(fb_bound, 0);
        std::vector<uint32_t> rebuilt85;
        size_t emitted85 = 0;
        bool mod_fused85 = false;

        struct Iw85 {
            std::vector<uint32_t> w;
            uint16_t op() const { return uint16_t(w[0] & 0xffff); }
            uint32_t wc() const { return w[0] >> 16; }
        };

        auto is_movable85 = [&](const Iw85& iw) -> bool {
            const uint16_t op = iw.op();
            const uint32_t wc = iw.wc();
            if (is_pure_op(op, iw.w.data(), wc, glsl_ext_id))
                return true;
            if (op == spv::OpLoad && wc >= 4 && iw.w[3] < fb_bound && ptr_root[iw.w[3]]) {
                if (wc >= 5 && (iw.w[4] & MemVolatile))
                    return false;
                return true;
            }
            return false;
        };

        for (const FnSpan& fn : funcs85) {
            std::vector<BlockSpan> bspans;
            std::vector<uint32_t> flbls;
            for (size_t i = fn.start; i < fn.end;) {
                const uint32_t wc = m.code[i] >> 16, op = m.code[i] & 0xffff;
                if (!wc || i + wc > fn.end)
                    break;
                if (op == spv::OpLabel && wc >= 2 && m.code[i + 1] < fb_bound) {
                    if (!bspans.empty())
                        bspans.back().end = i;
                    blk_of85[m.code[i + 1]] = int32_t(bspans.size());
                    flbls.push_back(m.code[i + 1]);
                    bspans.push_back({i, fn.end});
                } else if (op == spv::OpFunctionEnd && !bspans.empty()) {
                    bspans.back().end = i;
                }
                i += wc;
            }
            const size_t nb = bspans.size();
            if (nb < 7) {
                for (uint32_t l : flbls)
                    blk_of85[l] = -1;
                continue;
            }

            std::vector<std::vector<Iw85>> binsts(nb);
            std::vector<uint32_t> pred_cnt(nb, 0);
            std::vector<uint8_t> loop_prot(nb, 0);
            std::vector<uint32_t> sel_merge_cnt(nb, 0);
            std::vector<uint8_t> blk_has_phi_or_var(nb, 0);
            std::vector<uint8_t> blk_has_merge(nb, 0);
            std::vector<uint8_t> blk_has_demote_or_bar(nb, 0);
            loop_prot[0] = 1;

            for (size_t b = 0; b < nb; b++) {
                for (size_t i = bspans[b].start; i < bspans[b].end;) {
                    const uint32_t wc = m.code[i] >> 16;
                    const uint16_t op = uint16_t(m.code[i] & 0xffff);
                    if (!wc || i + wc > bspans[b].end)
                        break;
                    Iw85 iw;
                    iw.w.assign(m.code.begin() + ptrdiff_t(i), m.code.begin() + ptrdiff_t(i + wc));
                    if (op == spv::OpPhi || op == spv::OpVariable)
                        blk_has_phi_or_var[b] = 1;
                    if (op == spv::OpSelectionMerge && wc >= 2) {
                        blk_has_merge[b] = 1;
                        if (iw.w[1] < fb_bound && blk_of85[iw.w[1]] >= 0)
                            sel_merge_cnt[size_t(blk_of85[iw.w[1]])]++;
                    } else if (op == spv::OpLoopMerge && wc >= 3) {
                        blk_has_merge[b] = 1;
                        loop_prot[b] = 1;
                        if (iw.w[1] < fb_bound && blk_of85[iw.w[1]] >= 0)
                            loop_prot[size_t(blk_of85[iw.w[1]])] = 1;
                        if (iw.w[2] < fb_bound && blk_of85[iw.w[2]] >= 0)
                            loop_prot[size_t(blk_of85[iw.w[2]])] = 1;
                    } else if (op == OpDemoteToHelperInvocation || op == spv::OpControlBarrier) {
                        blk_has_demote_or_bar[b] = 1;
                    }
                    binsts[b].push_back(std::move(iw));
                    i += wc;
                }
                if (!binsts[b].empty()) {
                    const Iw85& tm = binsts[b].back();
                    for_each_term_target(tm.w.data(), tm.wc(), id_type, int_ty_words, [&](uint32_t lbl) {
                        if (lbl < fb_bound && blk_of85[lbl] >= 0)
                            pred_cnt[size_t(blk_of85[lbl])]++;
                    });
                }
            }

            std::vector<uint8_t> dead(nb, 0);
            auto parse_diamond = [&](size_t b, uint32_t& cond, size_t& tb, size_t& fb, size_t& mb) -> bool {
                if (dead[b] || binsts[b].size() < 3)
                    return false;
                const auto& bi = binsts[b];
                const Iw85& sm = bi[bi.size() - 2];
                const Iw85& br = bi[bi.size() - 1];
                if (sm.op() != spv::OpSelectionMerge || sm.wc() < 3 || br.op() != spv::OpBranchConditional ||
                    br.wc() < 4)
                    return false;
                const uint32_t ml = sm.w[1], tl = br.w[2], fl = br.w[3];
                if (ml >= fb_bound || tl >= fb_bound || fl >= fb_bound)
                    return false;
                const int32_t mi = blk_of85[ml], ti = blk_of85[tl], fi = blk_of85[fl];
                if (mi < 0 || ti < 0 || fi < 0)
                    return false;
                mb = size_t(mi);
                tb = size_t(ti);
                fb = size_t(fi);
                if (tb == fb || tb == mb || fb == mb || tb == b || fb == b || mb == b)
                    return false;
                if (dead[tb] || dead[fb] || dead[mb])
                    return false;
                if (pred_cnt[tb] != 1 || pred_cnt[fb] != 1 || pred_cnt[mb] != 2)
                    return false;
                if (loop_prot[tb] || loop_prot[fb] || loop_prot[mb] || sel_merge_cnt[mb] != 1)
                    return false;
                if (blk_has_phi_or_var[tb] || blk_has_phi_or_var[fb] || blk_has_merge[tb] || blk_has_merge[fb])
                    return false;
                if (blk_has_demote_or_bar[tb] || blk_has_demote_or_bar[fb])
                    return false;
                if (binsts[tb].size() < 2 || binsts[fb].size() < 2)
                    return false;
                const Iw85& t_tm = binsts[tb].back();
                const Iw85& f_tm = binsts[fb].back();
                if (t_tm.op() != spv::OpBranch || t_tm.wc() < 2 || t_tm.w[1] != ml)
                    return false;
                if (f_tm.op() != spv::OpBranch || f_tm.wc() < 2 || f_tm.w[1] != ml)
                    return false;
                cond = br.w[1];
                return true;
            };

            bool fn_fused = false;
            for (size_t b = 0; b < nb; b++) {
                for (;;) {
                    uint32_t c1 = 0, c2 = 0;
                    size_t t1 = 0, f1 = 0, m1 = 0, t2 = 0, f2 = 0, m2 = 0;
                    if (!parse_diamond(b, c1, t1, f1, m1))
                        break;
                    if (!parse_diamond(m1, c2, t2, f2, m2) || c1 != c2)
                        break;
                    if (m2 == b || m2 == t1 || m2 == f1 || m2 == m1 || t2 == b || t2 == t1 || t2 == f1 || f2 == b ||
                        f2 == t1 || f2 == f1)
                        break;

                    const auto& mi = binsts[m1];
                    size_t phi_end = 1;
                    bool bad_m1 = false;
                    std::unordered_map<uint32_t, uint32_t> phi_t, phi_f;
                    const uint32_t t1_lbl = flbls[t1], f1_lbl = flbls[f1];
                    const uint32_t t2_lbl = flbls[t2], f2_lbl = flbls[f2];
                    while (phi_end + 2 < mi.size() && mi[phi_end].op() == spv::OpPhi) {
                        const Iw85& piw = mi[phi_end];
                        if (piw.wc() != 7) {
                            bad_m1 = true;
                            break;
                        }
                        const uint32_t pid = piw.w[2];
                        uint32_t tv = 0, fv = 0;
                        bool got_t = false, got_f = false;
                        for (uint32_t k = 3; k + 1 < piw.wc(); k += 2) {
                            if (piw.w[k + 1] == t1_lbl) {
                                tv = piw.w[k];
                                got_t = true;
                            } else if (piw.w[k + 1] == f1_lbl) {
                                fv = piw.w[k];
                                got_f = true;
                            }
                        }
                        if (!got_t || !got_f) {
                            bad_m1 = true;
                            break;
                        }
                        phi_t[pid] = tv;
                        phi_f[pid] = fv;
                        phi_end++;
                    }
                    if (!bad_m1) {
                        for (const auto& [_, tv] : phi_t)
                            if (phi_t.count(tv))
                                bad_m1 = true;
                        for (const auto& [_, fv] : phi_f)
                            if (phi_f.count(fv))
                                bad_m1 = true;
                    }
                    if (bad_m1)
                        break;

                    const size_t body_start = phi_end;
                    const size_t body_end = mi.size() - 2; // before OpSelectionMerge, OpBranchConditional
                    const size_t body_n = body_end > body_start ? (body_end - body_start) : 0;
                    if (body_n > 32u)
                        break;

                    std::unordered_map<uint32_t, size_t> body_def_idx;
                    for (size_t j = 0; j < body_n; j++) {
                        const Iw85& iw = mi[body_start + j];
                        if (!is_movable85(iw)) {
                            bad_m1 = true;
                            break;
                        }
                        if (has_result_id(iw.op()) && iw.wc() >= 3)
                            body_def_idx[iw.w[2]] = j;
                    }
                    if (bad_m1)
                        break;

                    std::vector<uint8_t> uses_phi(body_n, 0);
                    for (size_t j = 0; j < body_n; j++) {
                        const Iw85& iw = mi[body_start + j];
                        for_each_id_operand(iw.op(), iw.wc(), [&](uint32_t k) {
                            const uint32_t v = iw.w[k];
                            if (phi_t.count(v))
                                uses_phi[j] = 1;
                            else if (auto it = body_def_idx.find(v); it != body_def_idx.end() && uses_phi[it->second])
                                uses_phi[j] = 1;
                        });
                    }

                    std::vector<uint8_t> needed_by_d2(body_n, 0);
                    auto mark_ref = [&](uint32_t v) {
                        if (auto it = body_def_idx.find(v); it != body_def_idx.end())
                            needed_by_d2[it->second] = 1;
                    };
                    for (size_t idx = 1; idx < binsts[t2].size(); idx++) {
                        const Iw85& iw = binsts[t2][idx];
                        for_each_id_operand(iw.op(), iw.wc(), [&](uint32_t k) { mark_ref(iw.w[k]); });
                    }
                    for (size_t idx = 1; idx < binsts[f2].size(); idx++) {
                        const Iw85& iw = binsts[f2][idx];
                        for_each_id_operand(iw.op(), iw.wc(), [&](uint32_t k) { mark_ref(iw.w[k]); });
                    }
                    for (size_t idx = 1; idx < binsts[m2].size() && binsts[m2][idx].op() == spv::OpPhi; idx++) {
                        const Iw85& iw = binsts[m2][idx];
                        for (uint32_t k = 3; k + 1 < iw.wc(); k += 2)
                            mark_ref(iw.w[k]);
                    }
                    for (size_t j = body_n; j--;) {
                        if (!needed_by_d2[j])
                            continue;
                        const Iw85& iw = mi[body_start + j];
                        for_each_id_operand(iw.op(), iw.wc(), [&](uint32_t k) { mark_ref(iw.w[k]); });
                    }

                    size_t hoist_cnt = 0, sink_cnt = 0;
                    for (size_t j = 0; j < body_n; j++) {
                        if (uses_phi[j] && needed_by_d2[j]) {
                            bad_m1 = true;
                            break;
                        }
                        if (needed_by_d2[j])
                            hoist_cnt++;
                        else
                            sink_cnt++;
                    }
                    if (bad_m1 || hoist_cnt > 8u || sink_cnt > 2u)
                        break;

                    // Perform zero-duplication fusion!
                    std::vector<Iw85> m1_phis(mi.begin() + 1, mi.begin() + ptrdiff_t(phi_end));
                    std::vector<Iw85> hoist_body, sink_body;
                    for (size_t j = 0; j < body_n; j++) {
                        if (needed_by_d2[j])
                            hoist_body.push_back(mi[body_start + j]);
                        else
                            sink_body.push_back(mi[body_start + j]);
                    }

                    // 1. Update B0: insert hoist_body before OpSelectionMerge, retarget merge to M2.
                    const uint32_t ctrl2 = mi[mi.size() - 2].w[2];
                    auto& b0 = binsts[b];
                    b0[b0.size() - 2].w[1] = flbls[m2];
                    b0[b0.size() - 2].w[2] |= ctrl2;
                    if (!hoist_body.empty())
                        b0.insert(b0.end() - 2, std::make_move_iterator(hoist_body.begin()),
                                  std::make_move_iterator(hoist_body.end()));

                    // 2. Append T2[1..] into T1 (rewriting phi_t) and F2[1..] into F1 (rewriting phi_f).
                    auto append_arm = [&](size_t dst_b, size_t src_b,
                                          const std::unordered_map<uint32_t, uint32_t>& pmap) {
                        binsts[dst_b].pop_back(); // drop OpBranch M1
                        for (size_t idx = 1; idx < binsts[src_b].size(); idx++) {
                            Iw85 iw = std::move(binsts[src_b][idx]);
                            if (!pmap.empty()) {
                                for_each_id_operand(iw.op(), iw.wc(), [&](uint32_t k) {
                                    if (auto it = pmap.find(iw.w[k]); it != pmap.end())
                                        iw.w[k] = it->second;
                                });
                            }
                            binsts[dst_b].push_back(std::move(iw));
                        }
                    };
                    append_arm(t1, t2, phi_t);
                    append_arm(f1, f2, phi_f);

                    // 3. Update M2: rewrite existing Phis (T2->T1, F2->F1, phi_t/phi_f), prepend m1_phis, insert
                    //    sink_body after all Phis.
                    auto& m2i = binsts[m2];
                    size_t m2_phi_end = 1;
                    while (m2_phi_end < m2i.size() && m2i[m2_phi_end].op() == spv::OpPhi) {
                        Iw85& piw = m2i[m2_phi_end];
                        for (uint32_t k = 3; k + 1 < piw.wc(); k += 2) {
                            if (piw.w[k + 1] == t2_lbl) {
                                piw.w[k + 1] = t1_lbl;
                                if (auto it = phi_t.find(piw.w[k]); it != phi_t.end())
                                    piw.w[k] = it->second;
                            } else if (piw.w[k + 1] == f2_lbl) {
                                piw.w[k + 1] = f1_lbl;
                                if (auto it = phi_f.find(piw.w[k]); it != phi_f.end())
                                    piw.w[k] = it->second;
                            }
                        }
                        m2_phi_end++;
                    }
                    if (!sink_body.empty())
                        m2i.insert(m2i.begin() + ptrdiff_t(m2_phi_end), std::make_move_iterator(sink_body.begin()),
                                   std::make_move_iterator(sink_body.end()));
                    if (!m1_phis.empty())
                        m2i.insert(m2i.begin() + 1, std::make_move_iterator(m1_phis.begin()),
                                   std::make_move_iterator(m1_phis.end()));

                    dead[m1] = 1;
                    dead[t2] = 1;
                    dead[f2] = 1;
                    drop_lbl85[flbls[m1]] = 1;
                    drop_lbl85[t2_lbl] = 1;
                    drop_lbl85[f2_lbl] = 1;
                    fn_fused = true;
                }
            }

            if (fn_fused) {
                mod_fused85 = true;
                if (rebuilt85.empty())
                    rebuilt85.reserve(m.code.size());
                rebuilt85.insert(rebuilt85.end(), m.code.begin() + ptrdiff_t(emitted85),
                                 m.code.begin() + ptrdiff_t(bspans[0].start));
                for (size_t b = 0; b < nb; b++) {
                    if (dead[b])
                        continue;
                    for (const Iw85& iw : binsts[b])
                        rebuilt85.insert(rebuilt85.end(), iw.w.begin(), iw.w.end());
                }
                rebuilt85.insert(rebuilt85.end(), m.code.begin() + ptrdiff_t(bspans.back().end),
                                 m.code.begin() + ptrdiff_t(fn.end));
                emitted85 = fn.end;
            }
            for (uint32_t l : flbls)
                blk_of85[l] = -1;
        }

        if (mod_fused85) {
            rebuilt85.insert(rebuilt85.end(), m.code.begin() + ptrdiff_t(emitted85), m.code.end());
            m.code = std::move(rebuilt85);
            strip_removed_meta(drop_lbl85);
        }
    }

    gvn_eliminate_observed_selects(m, info);
    gvn_flatten_nested_selects(m, info);

    // 8b. Share portable f32 denormal flush helper (Rule 10; only fires on portable !ftz modules with >= 4 sites).
    if (glsl_ext_id != 0) {
        const uint32_t b8c = m.bound;
        struct InstRec {
            size_t off;
            uint32_t wc;
            uint16_t op;
            uint32_t rid;
        };
        std::vector<InstRec> insts;
        insts.reserve(m.code.size() / 4);
        std::vector<uint32_t> def_ix(b8c, ~0u);
        std::vector<uint32_t> use_cnt(b8c, 0);
        for (size_t i = 0; i < m.code.size();) {
            const uint32_t wc = m.code[i] >> 16;
            const uint16_t op = uint16_t(m.code[i] & 0xffff);
            if (!wc || i + wc > m.code.size())
                break;
            const uint32_t rid = (has_result_id(op) && wc >= 3) ? m.code[i + 2] : 0u;
            const uint32_t ix = uint32_t(insts.size());
            insts.push_back({i, wc, op, rid});
            if (rid && rid < b8c)
                def_ix[rid] = ix;
            for_each_id_operand(op, wc, [&](uint32_t k) {
                const uint32_t id = m.code[i + k];
                if (id < b8c)
                    use_cnt[id]++;
            });
            i += wc;
        }
        struct FlushSite {
            uint32_t sel_ix, abs_ix, cmp_ix, mul_ix;
            uint32_t x_id, thr_id, zero_id;
            uint32_t f_ty, b_ty;
            bool nocontract;
        };
        std::unordered_map<uint64_t, std::vector<FlushSite>> groups;
        for (uint32_t j = 0; j < insts.size(); j++) {
            const InstRec& ir = insts[j];
            if (ir.op != spv::OpSelect || ir.wc != 6 || !ir.rid || ir.rid >= cur_bound || deco_bits[ir.rid])
                continue;
            const uint32_t f_ty = m.code[ir.off + 1];
            if (f_ty >= bound || ty_kind[f_ty] != TK_Float || ty_bits[f_ty] != 32)
                continue;
            const uint32_t cmp_id = m.code[ir.off + 3], mul_id = m.code[ir.off + 4], x_id = m.code[ir.off + 5];
            if (cmp_id >= cur_bound || mul_id >= cur_bound || def_ix[cmp_id] == ~0u || def_ix[mul_id] == ~0u)
                continue;
            if (use_cnt[cmp_id] != 1 || use_cnt[mul_id] != 1 || deco_bits[cmp_id] || deco_bits[mul_id] > 1u)
                continue;
            const uint32_t cmp_ix = def_ix[cmp_id], mul_ix = def_ix[mul_id];
            const InstRec& cr = insts[cmp_ix];
            const InstRec& mr = insts[mul_ix];
            if (cr.op != OpFOrdLessThan || cr.wc != 5 || mr.op != spv::OpFMul || mr.wc != 5)
                continue;
            const uint32_t abs_id = m.code[cr.off + 3], thr_id = m.code[cr.off + 4];
            const uint32_t mul_a = m.code[mr.off + 3], zero_id = m.code[mr.off + 4];
            if (mul_a != x_id || thr_id >= bound || !is_f32_const[thr_id] || f32_const_bits[thr_id] != 0x00800000u ||
                zero_id >= bound || !is_f32_const[zero_id] || f32_const_bits[zero_id] != 0u)
                continue;
            if (abs_id >= cur_bound || def_ix[abs_id] == ~0u || use_cnt[abs_id] != 1 || deco_bits[abs_id])
                continue;
            const uint32_t abs_ix = def_ix[abs_id];
            const InstRec& ar = insts[abs_ix];
            if (ar.op != spv::OpExtInst || ar.wc != 6 || m.code[ar.off + 3] != glsl_ext_id ||
                m.code[ar.off + 4] != 4u || m.code[ar.off + 5] != x_id)
                continue;
            const uint32_t b_ty = m.code[cr.off + 1];
            const bool nc = (deco_bits[mul_id] & 1u) != 0;
            const uint64_t gkey = (uint64_t(f_ty) << 33) | (uint64_t(b_ty) << 1) | uint64_t(nc);
            groups[gkey].push_back({j, abs_ix, cmp_ix, mul_ix, x_id, thr_id, zero_id, f_ty, b_ty, nc});
        }
        bool any_flush_fn = false;
        std::vector<uint8_t> drop_ix(insts.size(), 0);
        std::vector<uint8_t> drop_id(b8c, 0);
        std::unordered_map<uint32_t, std::pair<uint32_t, uint32_t>> call_repl; // sel_ix -> (fn_id, x_id)
        std::vector<uint32_t> helper_code;
        for (const auto& [gkey, vec] : groups) {
            if (vec.size() < 4)
                continue;
            any_flush_fn = true;
            const FlushSite& proto = vec[0];
            uint32_t fn_ty = 0;
            for (size_t i = 0; i < m.globals.size();) {
                const uint32_t wc = m.globals[i] >> 16, op = m.globals[i] & 0xffff;
                if (!wc || i + wc > m.globals.size())
                    break;
                if (op == spv::OpTypeFunction && wc == 4 && m.globals[i + 2] == proto.f_ty &&
                    m.globals[i + 3] == proto.f_ty) {
                    fn_ty = m.globals[i + 1];
                    break;
                }
                i += wc;
            }
            if (!fn_ty) {
                fn_ty = m.id();
                spv::Module::put(m.globals, spv::OpTypeFunction, {fn_ty, proto.f_ty, proto.f_ty});
            }
            const uint32_t fn = m.id(), p0 = m.id(), lbl = m.id(), fa = m.id(), cc = m.id(), pr = m.id(), res = m.id();
            spv::Module::put(helper_code, spv::OpFunction, {proto.f_ty, fn, spv::FnCtrlInline, fn_ty});
            spv::Module::put(helper_code, spv::OpFunctionParameter, {proto.f_ty, p0});
            spv::Module::put(helper_code, spv::OpLabel, {lbl});
            spv::Module::put(helper_code, spv::OpExtInst, {proto.f_ty, fa, glsl_ext_id, 4u, p0});
            spv::Module::put(helper_code, OpFOrdLessThan, {proto.b_ty, cc, fa, proto.thr_id});
            spv::Module::put(helper_code, spv::OpFMul, {proto.f_ty, pr, p0, proto.zero_id});
            if (proto.nocontract)
                m.decorate(pr, spv::DecNoContraction);
            spv::Module::put(helper_code, spv::OpSelect, {proto.f_ty, res, cc, pr, p0});
            spv::Module::put(helper_code, spv::OpReturnValue, {res});
            spv::Module::put(helper_code, spv::OpFunctionEnd, {});
            for (const FlushSite& s : vec) {
                drop_ix[s.abs_ix] = 1;
                drop_ix[s.cmp_ix] = 1;
                drop_ix[s.mul_ix] = 1;
                drop_id[insts[s.abs_ix].rid] = 1;
                drop_id[insts[s.cmp_ix].rid] = 1;
                drop_id[insts[s.mul_ix].rid] = 1;
                call_repl[s.sel_ix] = {fn, s.x_id};
            }
        }
        if (any_flush_fn) {
            std::vector<uint32_t> new_code;
            new_code.reserve(helper_code.size() + m.code.size());
            for (uint32_t j = 0; j < insts.size(); j++) {
                if (drop_ix[j])
                    continue;
                const InstRec& ir = insts[j];
                if (auto it = call_repl.find(j); it != call_repl.end()) {
                    spv::Module::put(new_code, spv::OpFunctionCall,
                                     {m.code[ir.off + 1], ir.rid, it->second.first, it->second.second});
                } else {
                    new_code.insert(new_code.end(), m.code.begin() + ptrdiff_t(ir.off),
                                    m.code.begin() + ptrdiff_t(ir.off + ir.wc));
                }
            }
            new_code.insert(new_code.end(), helper_code.begin(), helper_code.end());
            m.code = std::move(new_code);
            strip_removed_meta(drop_id);
        }
    }
}

void gvn_dce_module(spv::Module& m, GvnModuleInfo& info, const std::vector<uint32_t>& saved_split_code) {
    const uint32_t glsl_ext_id = info.glsl_ext_id;
    const uint32_t bound = info.bound;
    const auto& pure_helper_fn = info.pure_helper_fn;
    auto& deco_bits = info.deco_bits;
    auto strip_removed_meta = [&](const std::vector<uint8_t>& dropped_ids) {
        spv_opt::strip_removed_meta(m, dropped_ids);
    };

    // 9. Backward pure-instruction DCE over m.code, plus reverse pruning of unused scalar/composite constants in
    //    m.globals.
    {
        const uint32_t dce_bound = m.bound;
        deco_bits.assign(dce_bound, 0);
        for (size_t i = 0; i < m.annots.size();) {
            const uint32_t wc = m.annots[i] >> 16, op = m.annots[i] & 0xffff;
            if (!wc || i + wc > m.annots.size())
                break;
            if (op == spv::OpDecorate && wc >= 3 && m.annots[i + 1] < dce_bound)
                deco_bits[m.annots[i + 1]] |= (m.annots[i + 2] == spv::DecNoContraction ? 1u : 2u);
            i += wc;
        }
        struct InstRec {
            size_t off;
            uint32_t wc;
            uint16_t op;
            uint32_t rid;
        };
        std::vector<InstRec> insts;
        insts.reserve(m.code.size() / 4);
        std::vector<uint32_t> def_ix(dce_bound, ~0u);
        std::vector<uint32_t> use_cnt(dce_bound, 0);
        for (size_t i = 0; i < m.code.size();) {
            const uint32_t wc = m.code[i] >> 16;
            const uint16_t op = uint16_t(m.code[i] & 0xffff);
            if (!wc || i + wc > m.code.size())
                break;
            const uint32_t rid = (has_result_id(op) && wc >= 3) ? m.code[i + 2] : 0u;
            const uint32_t ix = uint32_t(insts.size());
            insts.push_back({i, wc, op, rid});
            if (rid && rid < dce_bound)
                def_ix[rid] = ix;
            for_each_id_operand(op, wc, [&](uint32_t k) {
                const uint32_t id = m.code[i + k];
                if (id < dce_bound)
                    use_cnt[id]++;
            });
            i += wc;
        }
        auto can_dce_inst = [&](const InstRec& ir) -> bool {
            if (!ir.rid || ir.rid >= dce_bound || deco_bits[ir.rid] > 1u)
                return false;
            if (ir.op == spv::OpFunctionCall)
                return ir.wc >= 4 && m.code[ir.off + 3] < bound && pure_helper_fn[m.code[ir.off + 3]];
            return ir.op == spv::OpPhi || is_pure_op(ir.op, &m.code[ir.off], ir.wc, glsl_ext_id);
        };
        // Exact backward mark-and-sweep liveness from all non-removable instructions so dead OpPhis and dead
        // self-referential OpPhi cycles are eliminated alongside unused pure instructions.
        std::vector<uint8_t> live_ix(insts.size(), 0);
        std::vector<uint32_t> work;
        work.reserve(insts.size() / 2);
        for (size_t j = 0; j < insts.size(); j++) {
            if (!can_dce_inst(insts[j])) {
                live_ix[j] = 1;
                work.push_back(uint32_t(j));
            }
        }
        while (!work.empty()) {
            const InstRec& ir = insts[work.back()];
            work.pop_back();
            for_each_id_operand(ir.op, ir.wc, [&](uint32_t k) {
                const uint32_t id = m.code[ir.off + k];
                if (id < dce_bound) {
                    const uint32_t dix = def_ix[id];
                    if (dix != ~0u && !live_ix[dix]) {
                        live_ix[dix] = 1;
                        work.push_back(dix);
                    }
                }
            });
        }
        std::vector<uint8_t> drop_id(dce_bound, 0);
        bool dce_any = false;
        for (size_t j = 0; j < insts.size(); j++) {
            if (!live_ix[j]) {
                dce_any = true;
                if (insts[j].rid < dce_bound)
                    drop_id[insts[j].rid] = 1;
            }
        }
        if (dce_any) {
            std::vector<uint32_t> new_code;
            new_code.reserve(m.code.size());
            std::fill(use_cnt.begin(), use_cnt.end(), 0);
            for (size_t j = 0; j < insts.size(); j++) {
                if (live_ix[j]) {
                    const InstRec& ir = insts[j];
                    new_code.insert(new_code.end(), m.code.begin() + ptrdiff_t(ir.off),
                                    m.code.begin() + ptrdiff_t(ir.off + ir.wc));
                    for_each_id_operand(ir.op, ir.wc, [&](uint32_t k) {
                        const uint32_t id = m.code[ir.off + k];
                        if (id < dce_bound)
                            use_cnt[id]++;
                    });
                }
            }
            m.code = std::move(new_code);
            strip_removed_meta(drop_id);
        }

        // Keep constants referenced by detached split-span helpers alive during constant pruning.
        if (!saved_split_code.empty()) {
            for (size_t i = 0; i < saved_split_code.size();) {
                const uint32_t wc = saved_split_code[i] >> 16;
                const uint16_t op = uint16_t(saved_split_code[i] & 0xffff);
                if (!wc || i + wc > saved_split_code.size())
                    break;
                for_each_id_operand(op, wc, [&](uint32_t k) {
                    const uint32_t id = saved_split_code[i + k];
                    if (id < dce_bound)
                        use_cnt[id]++;
                });
                i += wc;
            }
        }

        // Keep constants referenced by OpExecutionModeId (e.g. FPFastMathDefault) alive during constant pruning.
        for (size_t i = 0; i < m.modes.size();) {
            const uint32_t wc = m.modes[i] >> 16;
            const uint16_t op = uint16_t(m.modes[i] & 0xffff);
            if (!wc || i + wc > m.modes.size())
                break;
            if (op == spv::OpExecutionModeId) {
                for (uint32_t k = 3; k < wc; k++) {
                    const uint32_t id = m.modes[i + k];
                    if (id < dce_bound)
                        use_cnt[id]++;
                }
            }
            i += wc;
        }

        // Prune unused undecorated scalar/composite/null constant declarations from m.globals.
        struct GlobRec {
            size_t off;
            uint32_t wc;
            uint16_t op;
            uint32_t rid;
        };
        std::vector<GlobRec> globs;
        globs.reserve(m.globals.size() / 4);
        for (size_t i = 0; i < m.globals.size();) {
            const uint32_t wc = m.globals[i] >> 16;
            const uint16_t op = uint16_t(m.globals[i] & 0xffff);
            if (!wc || i + wc > m.globals.size())
                break;
            uint32_t rid = 0;
            if ((op >= spv::OpConstantTrue && op <= OpConstantNull) && wc >= 3)
                rid = m.globals[i + 2];
            globs.push_back({i, wc, op, rid});
            if (op == spv::OpTypeArray && wc >= 4 && m.globals[i + 3] < dce_bound) {
                use_cnt[m.globals[i + 3]]++;
            } else if (op == spv::OpVariable && wc >= 5 && m.globals[i + 4] < dce_bound) {
                use_cnt[m.globals[i + 4]]++;
            } else if ((op == spv::OpConstantComposite || op == OpSpecConstantComposite) && wc >= 4) {
                for (uint32_t k = 3; k < wc; k++)
                    if (m.globals[i + k] < dce_bound)
                        use_cnt[m.globals[i + k]]++;
            } else if (op == OpSpecConstantOp && wc >= 5) {
                for (uint32_t k = 4; k < wc; k++)
                    if (m.globals[i + k] < dce_bound)
                        use_cnt[m.globals[i + k]]++;
            }
            i += wc;
        }
        std::vector<uint8_t> drop_g(globs.size(), 0);
        std::vector<uint8_t> drop_gid(dce_bound, 0);
        bool pruned_any = false;
        for (size_t j = globs.size(); j--;) {
            const GlobRec& gr = globs[j];
            if (!gr.rid || gr.rid >= dce_bound || deco_bits[gr.rid] != 0 || use_cnt[gr.rid] != 0)
                continue;
            if (gr.op != spv::OpConstantTrue && gr.op != spv::OpConstantFalse && gr.op != spv::OpConstant &&
                gr.op != spv::OpConstantComposite && gr.op != OpConstantNull)
                continue;
            drop_g[j] = 1;
            drop_gid[gr.rid] = 1;
            pruned_any = true;
            if (gr.op == spv::OpConstantComposite) {
                for (uint32_t k = 3; k < gr.wc; k++) {
                    const uint32_t cid = m.globals[gr.off + k];
                    if (cid < dce_bound && use_cnt[cid] > 0)
                        use_cnt[cid]--;
                }
            }
        }
        if (pruned_any) {
            std::vector<uint32_t> new_globals;
            new_globals.reserve(m.globals.size());
            for (size_t j = 0; j < globs.size(); j++) {
                if (!drop_g[j]) {
                    const GlobRec& gr = globs[j];
                    new_globals.insert(new_globals.end(), m.globals.begin() + ptrdiff_t(gr.off),
                                       m.globals.begin() + ptrdiff_t(gr.off + gr.wc));
                }
            }
            m.globals = std::move(new_globals);
            strip_removed_meta(drop_gid);
        }
    }
}

} // namespace xlat::ir::spv_opt
