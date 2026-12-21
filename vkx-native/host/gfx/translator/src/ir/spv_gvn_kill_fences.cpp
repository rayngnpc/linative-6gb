// Step 7a2: State-refined SSA live-range kill fences for constant-state routing scalars.
#include "spv_opt_internal.h"

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xlat::ir::spv_opt {

void gvn_insert_state_kill_fences(spv::Module& m, GvnModuleInfo& info) {
    const uint32_t bound = info.bound;
    uint32_t& cur_bound = info.cur_bound;
    bool& mod_has_priv_state_cand = info.mod_has_priv_state_cand;
    const auto& ptr_pointee = info.ptr_pointee;
    const auto& int_ty_words = info.int_ty_words;
    const auto& ty_kind = info.ty_kind;
    const auto& ty_bits = info.ty_bits;
    const auto& id_type = info.id_type;
    const auto& root_var = info.root_var;
    const auto& root_sc = info.root_sc;
    const auto& var_ptr_ty = info.var_ptr_ty;
    const auto& var_volatile = info.var_volatile;
    auto& deco_bits = info.deco_bits;
    auto id_is_const = [&](uint32_t id, uint64_t& out) -> bool { return info.id_is_const(id, out); };
    auto rebuild_deco_bits = [&]() { info.rebuild_deco_bits(m); };

    // 7a2. State-refined SSA live-range kill fences (pre-7b):
    //      When a function routes structured control flow through a single-function constant-state scalar variable S
    //      (e.g. a Ramsey branch-routing Private scalar), SSA values defined before a state-split merge block M can
    //      appear CFG-live down a predecessor edge P -> M whose arriving S states can never reach any use of the
    //      value. Inserting pruned-IDF OpPhi(X [live preds], OpUndef [dead preds]) kill fences at high-payoff merge
    //      blocks (>= 8 simultaneously state-dead values) severs those phantom live ranges for downstream register
    //      allocation while preserving 100% exact runtime semantics; Step 7b then immediately coalesces
    //      complementary OpUndef-Phis and deduplicates identical fences.
    {
        bool any_fn_ge4_lbls = false;
        if (mod_has_priv_state_cand) {
            uint32_t cl = 0;
            for (size_t i = 0; i < m.code.size();) {
                const uint32_t wc = m.code[i] >> 16, op = m.code[i] & 0xffff;
                if (!wc || i + wc > m.code.size())
                    break;
                if (op == spv::OpFunction)
                    cl = 0;
                else if (op == spv::OpLabel && ++cl >= 4u) {
                    any_fn_ge4_lbls = true;
                    break;
                }
                i += wc;
            }
        }
        if (any_fn_ge4_lbls) {
            std::vector<uint8_t> plain_val_ty(cur_bound, 0);
            std::unordered_map<uint32_t, uint32_t> undef_by_ty7;
            std::vector<uint8_t> priv_has_init7(cur_bound, 0);
            std::vector<uint64_t> priv_init_val7(cur_bound, 0);
            for (size_t i = 0; i < m.globals.size();) {
                const uint32_t wc = m.globals[i] >> 16, op = m.globals[i] & 0xffff;
                if (!wc || i + wc > m.globals.size())
                    break;
                if ((op == spv::OpTypeInt || op == spv::OpTypeFloat) && wc >= 3 && m.globals[i + 1] < cur_bound) {
                    plain_val_ty[m.globals[i + 1]] = 1;
                } else if (op == spv::OpTypeVector && wc >= 4 && m.globals[i + 1] < cur_bound &&
                           m.globals[i + 2] < cur_bound && plain_val_ty[m.globals[i + 2]]) {
                    plain_val_ty[m.globals[i + 1]] = 1;
                } else if (op == spv::OpUndef && wc == 3) {
                    undef_by_ty7.emplace(m.globals[i + 1], m.globals[i + 2]);
                } else if (op == spv::OpVariable && wc == 5 && m.globals[i + 3] == spv::Private &&
                           m.globals[i + 2] < cur_bound) {
                    uint64_t iv = 0;
                    if (id_is_const(m.globals[i + 4], iv)) {
                        priv_has_init7[m.globals[i + 2]] = 1;
                        priv_init_val7[m.globals[i + 2]] = iv;
                    }
                }
                i += wc;
            }
            auto get_undef7 = [&](uint32_t ty) -> uint32_t {
                if (auto it = undef_by_ty7.find(ty); it != undef_by_ty7.end())
                    return it->second;
                const uint32_t uid = m.id();
                spv::Module::put(m.globals, spv::OpUndef, {ty, uid});
                undef_by_ty7.emplace(ty, uid);
                return uid;
            };

            struct InstRec7c {
                size_t off;
                uint32_t wc;
                uint16_t op;
                int32_t blk;
            };
            std::vector<InstRec7c> insts7;
            insts7.reserve(m.code.size() / 4);
            struct FnRange7c {
                uint32_t inst_begin, inst_end;
            };
            std::vector<FnRange7c> fn_ranges7;
            {
                uint32_t fbeg = 0;
                bool in_f = false;
                for (size_t i = 0; i < m.code.size();) {
                    const uint32_t wc = m.code[i] >> 16;
                    const uint16_t op = uint16_t(m.code[i] & 0xffff);
                    if (!wc || i + wc > m.code.size())
                        break;
                    const uint32_t ix = uint32_t(insts7.size());
                    if (op == spv::OpFunction) {
                        fbeg = ix;
                        in_f = true;
                    }
                    insts7.push_back({i, wc, op, -1});
                    if (op == spv::OpFunctionEnd && in_f) {
                        fn_ranges7.push_back({fbeg, ix + 1u});
                        in_f = false;
                    }
                    i += wc;
                }
            }
            std::vector<int32_t> priv_owner7(cur_bound, -1);
            for (size_t fi = 0; fi < fn_ranges7.size(); fi++) {
                for (uint32_t j = fn_ranges7[fi].inst_begin; j < fn_ranges7[fi].inst_end; j++) {
                    const InstRec7c& ir = insts7[j];
                    const uint32_t* w = &m.code[ir.off];
                    for_each_id_operand(ir.op, ir.wc, [&](uint32_t k) {
                        const uint32_t id = w[k];
                        if (id < bound && root_var[id] == id && root_sc[id] == spv::Private) {
                            if (priv_owner7[id] == -1)
                                priv_owner7[id] = int32_t(fi);
                            else if (priv_owner7[id] != int32_t(fi))
                                priv_owner7[id] = -2;
                        }
                    });
                }
            }
            std::unordered_set<uint32_t> ep_fn_ids7;
            for (size_t i = 0; i < m.entries.size();) {
                const uint32_t wc = m.entries[i] >> 16, op = m.entries[i] & 0xffff;
                if (!wc || i + wc > m.entries.size())
                    break;
                if (op == spv::OpEntryPoint && wc >= 4)
                    ep_fn_ids7.insert(m.entries[i + 2]);
                i += wc;
            }

            std::unordered_map<uint32_t, std::vector<uint32_t>> fence_phis; // OpLabel inst ix -> raw phi words
            bool inserted_any_fence = false;
            std::vector<int32_t> blk_of7c(cur_bound, -1);

            for (size_t fi = 0; fi < fn_ranges7.size(); fi++) {
                const FnRange7c& fr = fn_ranges7[fi];
                const uint32_t fn_id = (fr.inst_begin < insts7.size() && insts7[fr.inst_begin].wc >= 3)
                                           ? m.code[insts7[fr.inst_begin].off + 2]
                                           : 0u;
                const bool is_entry_fn = ep_fn_ids7.count(fn_id) != 0;

                std::vector<uint32_t> blk_lbl, lbl_ix;
                int32_t cur_b = -1;
                for (uint32_t j = fr.inst_begin; j < fr.inst_end; j++) {
                    InstRec7c& ir = insts7[j];
                    if (ir.op == spv::OpLabel && ir.wc >= 2 && m.code[ir.off + 1] < cur_bound) {
                        cur_b = int32_t(blk_lbl.size());
                        blk_of7c[m.code[ir.off + 1]] = cur_b;
                        blk_lbl.push_back(m.code[ir.off + 1]);
                        lbl_ix.push_back(j);
                    } else if (ir.op == spv::OpFunctionEnd) {
                        cur_b = -1;
                    }
                    ir.blk = cur_b;
                }
                const size_t nb = blk_lbl.size();
                if (nb < 4 || nb > 16384u) {
                    for (uint32_t l : blk_lbl)
                        blk_of7c[l] = -1;
                    continue;
                }

                // Find single-function Private constant-state variable S in this function.
                struct SCand7c {
                    bool bad = false;
                    uint32_t n_loads = 0, n_stores = 0;
                };
                std::unordered_map<uint32_t, SCand7c> scands;
                std::unordered_map<uint32_t, uint32_t> def_ix_f;
                std::unordered_map<uint32_t, uint32_t> lnot_f;
                for (uint32_t j = fr.inst_begin; j < fr.inst_end; j++) {
                    const InstRec7c& ir = insts7[j];
                    const uint32_t* w = &m.code[ir.off];
                    if (has_result_id(ir.op) && ir.wc >= 3 && ir.blk >= 0 && ir.op != spv::OpLabel) {
                        def_ix_f[w[2]] = j;
                        if (ir.op == spv::OpLogicalNot && ir.wc == 4 && w[2] < cur_bound && !deco_bits[w[2]])
                            lnot_f[w[2]] = w[3];
                    }
                }
                for (uint32_t j = fr.inst_begin; j < fr.inst_end; j++) {
                    const InstRec7c& ir = insts7[j];
                    const uint32_t* w = &m.code[ir.off];
                    for_each_id_operand(ir.op, ir.wc, [&](uint32_t k) {
                        const uint32_t id = w[k];
                        if (id >= bound || root_var[id] != id || root_sc[id] != spv::Private ||
                            priv_owner7[id] != int32_t(fi) || var_volatile[id])
                            return;
                        const uint32_t pty = var_ptr_ty[id];
                        const uint32_t pt = pty < bound ? ptr_pointee[pty] : 0u;
                        if (pt >= bound || ty_kind[pt] != TK_Int || ty_bits[pt] != 32)
                            return;
                        SCand7c& sc = scands[id];
                        if (sc.bad)
                            return;
                        if (ir.blk < 0) {
                            sc.bad = true;
                            return;
                        }
                        if (ir.op == spv::OpLoad && k == 3 && ir.wc == 4 && w[2] < cur_bound && !deco_bits[w[2]]) {
                            sc.n_loads++;
                        } else if (ir.op == spv::OpStore && k == 1 && ir.wc == 3) {
                            uint64_t kv = 0;
                            bool ok_v = id_is_const(w[2], kv);
                            if (!ok_v) {
                                if (auto dit = def_ix_f.find(w[2]); dit != def_ix_f.end()) {
                                    const InstRec7c& dir = insts7[dit->second];
                                    if (dir.op == spv::OpSelect && dir.wc == 6) {
                                        uint64_t k1 = 0, k2 = 0;
                                        if (id_is_const(m.code[dir.off + 4], k1) &&
                                            id_is_const(m.code[dir.off + 5], k2))
                                            ok_v = true;
                                    }
                                }
                            }
                            if (ok_v)
                                sc.n_stores++;
                            else
                                sc.bad = true;
                        } else {
                            sc.bad = true;
                        }
                    });
                }
                uint32_t state_var = 0, best_score = 0;
                for (const auto& [vid, sc] : scands) {
                    if (sc.bad || sc.n_loads < 2 || sc.n_stores < 2)
                        continue;
                    const uint32_t score = sc.n_loads * 4u + sc.n_stores;
                    if (score > best_score || (score == best_score && vid < state_var)) {
                        best_score = score;
                        state_var = vid;
                    }
                }
                if (!state_var) {
                    for (uint32_t l : blk_lbl)
                        blk_of7c[l] = -1;
                    continue;
                }

                // Build CFG + dominator tree + dominance frontiers.
                std::vector<std::vector<uint32_t>> succ(nb), pred(nb);
                std::vector<uint32_t> blk_br_c(nb, 0);
                std::vector<int32_t> blk_br_t(nb, -1), blk_br_f(nb, -1);
                auto add_e = [&](int32_t from, uint32_t to_lbl) {
                    if (from < 0 || to_lbl >= cur_bound)
                        return;
                    const int32_t to = blk_of7c[to_lbl];
                    if (to < 0)
                        return;
                    auto& su = succ[size_t(from)];
                    if (std::find(su.begin(), su.end(), uint32_t(to)) == su.end()) {
                        su.push_back(uint32_t(to));
                        pred[size_t(to)].push_back(uint32_t(from));
                    }
                };
                for (uint32_t j = fr.inst_begin; j < fr.inst_end; j++) {
                    const InstRec7c& ir = insts7[j];
                    const uint32_t* w = &m.code[ir.off];
                    if (ir.op == spv::OpBranch && ir.wc >= 2) {
                        add_e(ir.blk, w[1]);
                    } else if (ir.op == spv::OpBranchConditional && ir.wc >= 4) {
                        add_e(ir.blk, w[2]);
                        add_e(ir.blk, w[3]);
                        if (ir.blk >= 0 && w[2] < cur_bound && w[3] < cur_bound) {
                            blk_br_c[size_t(ir.blk)] = w[1];
                            blk_br_t[size_t(ir.blk)] = blk_of7c[w[2]];
                            blk_br_f[size_t(ir.blk)] = blk_of7c[w[3]];
                        }
                    } else if (ir.op == spv::OpSwitch && ir.wc >= 3) {
                        add_e(ir.blk, w[2]);
                        const uint32_t sel = w[1];
                        const uint32_t sel_ty = sel < id_type.size() ? id_type[sel] : 0u;
                        const uint32_t lit_w = sel_ty < bound ? int_ty_words[sel_ty] : 1u;
                        const uint32_t step = lit_w + 1u;
                        for (uint32_t k = 3u + lit_w; k < ir.wc; k += step)
                            add_e(ir.blk, w[k]);
                    }
                }
                const SpvDomTree dom = build_dom_tree(nb, succ, pred);

                // Intern states & run forward state reachability.
                std::unordered_map<uint64_t, uint8_t> val_to_bit;
                std::vector<uint64_t> bit_to_val;
                std::vector<uint8_t> bit_is_known;
                const bool has_exact_init = is_entry_fn && state_var < cur_bound && priv_has_init7[state_var];
                const bool need_unknown = !has_exact_init && is_entry_fn;
                if (need_unknown) {
                    bit_to_val.push_back(0);
                    bit_is_known.push_back(0);
                }
                auto intern_st = [&](uint64_t v) -> int {
                    auto it = val_to_bit.find(v);
                    if (it != val_to_bit.end())
                        return it->second;
                    if (bit_to_val.size() >= 64u)
                        return -1;
                    const uint8_t bit = uint8_t(bit_to_val.size());
                    val_to_bit.emplace(v, bit);
                    bit_to_val.push_back(v);
                    bit_is_known.push_back(1);
                    return bit;
                };
                bool st_ok = true;
                if (has_exact_init)
                    st_ok = intern_st(priv_init_val7[state_var]) >= 0;
                for (uint32_t j = fr.inst_begin; j < fr.inst_end && st_ok; j++) {
                    const InstRec7c& ir = insts7[j];
                    if (ir.op != spv::OpStore || ir.wc != 3 || m.code[ir.off + 1] != state_var)
                        continue;
                    const uint32_t val = m.code[ir.off + 2];
                    uint64_t kv = 0;
                    if (id_is_const(val, kv)) {
                        if (intern_st(kv) < 0)
                            st_ok = false;
                    } else {
                        const InstRec7c& dir = insts7[def_ix_f[val]];
                        uint64_t k1 = 0, k2 = 0;
                        id_is_const(m.code[dir.off + 4], k1);
                        id_is_const(m.code[dir.off + 5], k2);
                        if (intern_st(k1) < 0 || intern_st(k2) < 0)
                            st_ok = false;
                    }
                }
                const uint32_t n_states = uint32_t(bit_to_val.size());
                if (!st_ok || n_states < 2 || n_states > 64) {
                    for (uint32_t l : blk_lbl)
                        blk_of7c[l] = -1;
                    continue;
                }

                std::vector<uint32_t> blk_beg(nb), blk_end(nb);
                for (size_t b = 0; b < nb; b++) {
                    blk_beg[b] = lbl_ix[b];
                    blk_end[b] = (b + 1 < nb) ? lbl_ix[b + 1] : (fr.inst_end > 0 ? fr.inst_end - 1u : 0u);
                }
                auto canon_c7 = [&](uint32_t c, bool& neg) -> uint32_t {
                    neg = false;
                    for (int step = 0; step < 4; step++) {
                        auto it = lnot_f.find(c);
                        if (it == lnot_f.end())
                            break;
                        c = it->second;
                        neg = !neg;
                    }
                    return c;
                };
                struct SLoad7 {
                    uint32_t rid;
                    uint64_t mask;
                    bool is_cur;
                };
                auto eval_c7 = [&](uint32_t cid, const std::vector<SLoad7>& sloads, int cur_sv) -> int8_t {
                    auto rec = [&](auto&& self, uint32_t v, int d) -> int8_t {
                        if (d > 8)
                            return -1;
                        uint64_t kv = 0;
                        if (id_is_const(v, kv))
                            return kv ? 1 : 0;
                        auto dit = def_ix_f.find(v);
                        if (dit == def_ix_f.end())
                            return -1;
                        const InstRec7c& dir = insts7[dit->second];
                        const uint32_t* dw = &m.code[dir.off];
                        if ((dir.op == spv::OpIEqual || dir.op == spv::OpINotEqual) && dir.wc == 5) {
                            uint64_t cv = 0;
                            uint32_t lid = 0;
                            if (id_is_const(dw[4], cv))
                                lid = dw[3];
                            else if (id_is_const(dw[3], cv))
                                lid = dw[4];
                            else
                                return -1;
                            for (const SLoad7& sl : sloads) {
                                if (sl.rid != lid)
                                    continue;
                                const uint64_t lm = (sl.is_cur && cur_sv >= 0) ? (uint64_t(1) << cur_sv) : sl.mask;
                                if (need_unknown && (lm & 1ull))
                                    return -1;
                                auto vit = val_to_bit.find(cv);
                                int8_t eq = -1;
                                if (vit == val_to_bit.end())
                                    eq = 0;
                                else {
                                    const uint64_t cb = uint64_t(1) << vit->second;
                                    if (lm == cb)
                                        eq = 1;
                                    else if ((lm & cb) == 0)
                                        eq = 0;
                                }
                                if (eq < 0)
                                    return -1;
                                return (dir.op == spv::OpIEqual) ? eq : int8_t(1 - eq);
                            }
                            return -1;
                        }
                        if (dir.op == spv::OpLogicalNot && dir.wc == 4) {
                            const int8_t x = self(self, dw[3], d + 1);
                            return x < 0 ? -1 : int8_t(1 - x);
                        }
                        if (dir.op == spv::OpLogicalOr && dir.wc == 5) {
                            const int8_t x = self(self, dw[3], d + 1);
                            if (x == 1)
                                return 1;
                            const int8_t y = self(self, dw[4], d + 1);
                            if (y == 1)
                                return 1;
                            return (x == 0 && y == 0) ? 0 : -1;
                        }
                        if (dir.op == spv::OpLogicalAnd && dir.wc == 5) {
                            const int8_t x = self(self, dw[3], d + 1);
                            if (x == 0)
                                return 0;
                            const int8_t y = self(self, dw[4], d + 1);
                            if (y == 0)
                                return 0;
                            return (x == 1 && y == 1) ? 1 : -1;
                        }
                        return -1;
                    };
                    return rec(rec, cid, 0);
                };
                std::vector<SLoad7> sl_tmp;
                auto sim_blk7 = [&](uint32_t b, uint8_t s_in, std::vector<std::pair<uint32_t, uint64_t>>& out_e) {
                    out_e.clear();
                    sl_tmp.clear();
                    uint64_t cur_m = uint64_t(1) << s_in;
                    uint32_t sel_c = 0;
                    uint64_t sel_tm = 0, sel_fm = 0;
                    bool has_cur_ld = false;
                    for (uint32_t j = blk_beg[b]; j < blk_end[b]; j++) {
                        const InstRec7c& ir = insts7[j];
                        const uint32_t* w = &m.code[ir.off];
                        if (ir.op == spv::OpLoad && ir.wc == 4 && w[3] == state_var) {
                            sl_tmp.push_back({w[2], cur_m, true});
                            has_cur_ld = true;
                        } else if (ir.op == spv::OpStore && ir.wc == 3 && w[1] == state_var) {
                            for (SLoad7& sl : sl_tmp)
                                sl.is_cur = false;
                            has_cur_ld = false;
                            uint64_t kv = 0;
                            if (id_is_const(w[2], kv)) {
                                cur_m = uint64_t(1) << val_to_bit[kv];
                                sel_c = 0;
                            } else {
                                const InstRec7c& dir = insts7[def_ix_f[w[2]]];
                                const uint32_t* dw = &m.code[dir.off];
                                uint64_t k1 = 0, k2 = 0;
                                id_is_const(dw[4], k1);
                                id_is_const(dw[5], k2);
                                sel_c = dw[3];
                                sel_tm = uint64_t(1) << val_to_bit[k1];
                                sel_fm = uint64_t(1) << val_to_bit[k2];
                                cur_m = sel_tm | sel_fm;
                            }
                        }
                    }
                    if (succ[b].empty())
                        return;
                    if (blk_br_c[b] && blk_br_t[b] >= 0 && blk_br_f[b] >= 0 && blk_br_t[b] != blk_br_f[b]) {
                        uint64_t mt = 0, mf = 0;
                        bool msel = false;
                        if (sel_c != 0) {
                            bool nb1 = false, ns1 = false;
                            if (canon_c7(blk_br_c[b], nb1) == canon_c7(sel_c, ns1)) {
                                msel = true;
                                mt = (nb1 == ns1) ? sel_tm : sel_fm;
                                mf = (nb1 == ns1) ? sel_fm : sel_tm;
                            }
                        }
                        if (!msel) {
                            if (has_cur_ld) {
                                uint64_t rem = cur_m;
                                while (rem) {
                                    const int sv = __builtin_ctzll(rem);
                                    rem &= rem - 1ull;
                                    const int8_t ev = eval_c7(blk_br_c[b], sl_tmp, sv);
                                    if (ev != 0)
                                        mt |= (uint64_t(1) << sv);
                                    if (ev != 1)
                                        mf |= (uint64_t(1) << sv);
                                }
                            } else {
                                const int8_t ev = eval_c7(blk_br_c[b], sl_tmp, -1);
                                if (ev != 0)
                                    mt = cur_m;
                                if (ev != 1)
                                    mf = cur_m;
                            }
                        }
                        if (mt && dom.rpo_num[size_t(blk_br_t[b])] >= 0)
                            out_e.push_back({uint32_t(blk_br_t[b]), mt});
                        if (mf && dom.rpo_num[size_t(blk_br_f[b])] >= 0)
                            out_e.push_back({uint32_t(blk_br_f[b]), mf});
                        return;
                    }
                    for (uint32_t sb : succ[b])
                        if (dom.rpo_num[sb] >= 0)
                            out_e.push_back({sb, cur_m});
                };

                std::vector<uint64_t> in_st(nb, 0), done_st(nb, 0);
                if (has_exact_init)
                    in_st[0] = uint64_t(1) << val_to_bit[priv_init_val7[state_var]];
                else if (need_unknown)
                    in_st[0] = 1ull;
                else
                    in_st[0] = (n_states == 64u) ? ~uint64_t(0) : ((uint64_t(1) << n_states) - 1ull);

                struct RevT7 {
                    uint32_t p;
                    uint8_t s_in;
                    uint64_t s_out_mask;
                };
                std::vector<std::vector<RevT7>> rev_t(nb);
                std::vector<uint32_t> fwl = {0u};
                std::vector<uint8_t> in_fwl(nb, 0);
                in_fwl[0] = 1;
                std::vector<std::pair<uint32_t, uint64_t>> out_tmp;
                while (!fwl.empty()) {
                    const uint32_t b = fwl.back();
                    fwl.pop_back();
                    in_fwl[b] = 0;
                    uint64_t todo = in_st[b] & ~done_st[b];
                    done_st[b] |= todo;
                    while (todo) {
                        const uint8_t sv = uint8_t(__builtin_ctzll(todo));
                        todo &= todo - 1ull;
                        sim_blk7(b, sv, out_tmp);
                        for (const auto& [sb, om] : out_tmp) {
                            rev_t[sb].push_back({b, sv, om});
                            if ((in_st[sb] & om) != om) {
                                in_st[sb] |= om;
                                if (!in_fwl[sb]) {
                                    in_fwl[sb] = 1;
                                    fwl.push_back(sb);
                                }
                            }
                        }
                    }
                }

                // Compute per-predecessor edge state masks edge_mask[b][pi] and mark state-split merge blocks.
                std::vector<std::vector<uint64_t>> edge_mask(nb);
                std::vector<uint8_t> is_split_merge(nb, 0);
                uint32_t n_split = 0;
                for (uint32_t b : dom.order) {
                    if (pred[b].size() < 2)
                        continue;
                    edge_mask[b].assign(pred[b].size(), 0ull);
                    for (const RevT7& rt : rev_t[b]) {
                        for (size_t pi = 0; pi < pred[b].size(); pi++) {
                            if (pred[b][pi] == rt.p) {
                                edge_mask[b][pi] |= rt.s_out_mask;
                                break;
                            }
                        }
                    }
                    uint64_t first_m = 0;
                    bool has_first = false, differs = false;
                    for (size_t pi = 0; pi < pred[b].size(); pi++) {
                        if (dom.rpo_num[pred[b][pi]] < 0)
                            continue;
                        const uint64_t em = edge_mask[b][pi];
                        if (!has_first) {
                            first_m = em;
                            has_first = true;
                        } else if (em != first_m) {
                            differs = true;
                            break;
                        }
                    }
                    if (differs) {
                        is_split_merge[b] = 1;
                        n_split++;
                    }
                }
                if (!n_split) {
                    for (uint32_t l : blk_lbl)
                        blk_of7c[l] = -1;
                    continue;
                }

                // Dominance frontiers.
                std::vector<std::vector<uint32_t>> df(nb);
                for (uint32_t b : dom.order) {
                    if (pred[b].size() < 2)
                        continue;
                    for (uint32_t p : pred[b]) {
                        if (dom.rpo_num[p] < 0)
                            continue;
                        int32_t runner = int32_t(p);
                        while (runner >= 0 && runner != dom.idom[b]) {
                            auto& dfr = df[size_t(runner)];
                            if (std::find(dfr.begin(), dfr.end(), b) == dfr.end())
                                dfr.push_back(b);
                            runner = dom.idom[size_t(runner)];
                        }
                    }
                }

                // Collect candidate undecorated plain scalar/vector SSA values and their exact use sites.
                struct UseSite7c {
                    uint32_t ub;   // regular use block, or incoming pred block for OpPhi
                    uint32_t sb;   // OpPhi block (if is_phi), else ub
                    uint32_t ix;   // insts7 index
                    uint32_t opnd; // word offset in instruction
                    bool is_phi;
                };
                struct ValCand7c {
                    uint32_t id = 0;
                    uint32_t ty = 0;
                    uint32_t db = 0;
                    bool has_xblk = false;
                    std::vector<UseSite7c> uses;
                };
                std::unordered_map<uint32_t, size_t> cand_ix;
                std::vector<ValCand7c> cands;
                for (uint32_t j = fr.inst_begin; j < fr.inst_end; j++) {
                    const InstRec7c& ir = insts7[j];
                    if (ir.blk < 0 || dom.rpo_num[size_t(ir.blk)] < 0)
                        continue;
                    const uint32_t* w = &m.code[ir.off];
                    if (has_result_id(ir.op) && ir.wc >= 3 && ir.op != spv::OpLabel && ir.op != spv::OpVariable &&
                        w[2] < cur_bound && !deco_bits[w[2]] && w[1] < cur_bound && plain_val_ty[w[1]]) {
                        cand_ix[w[2]] = cands.size();
                        cands.push_back({w[2], w[1], uint32_t(ir.blk), false, {}});
                    }
                }
                for (uint32_t j = fr.inst_begin; j < fr.inst_end; j++) {
                    const InstRec7c& ir = insts7[j];
                    if (ir.blk < 0 || dom.rpo_num[size_t(ir.blk)] < 0)
                        continue;
                    const uint32_t* w = &m.code[ir.off];
                    if (ir.op == spv::OpPhi) {
                        for (uint32_t k = 3; k + 1 < ir.wc; k += 2) {
                            auto it = cand_ix.find(w[k]);
                            if (it == cand_ix.end())
                                continue;
                            const uint32_t pl = w[k + 1];
                            if (pl >= cur_bound || blk_of7c[pl] < 0)
                                continue;
                            const uint32_t pb = uint32_t(blk_of7c[pl]);
                            if (dom.rpo_num[pb] < 0)
                                continue;
                            ValCand7c& vc = cands[it->second];
                            vc.uses.push_back({pb, uint32_t(ir.blk), j, k, true});
                            if (pb != vc.db)
                                vc.has_xblk = true;
                        }
                    } else {
                        for_each_id_operand(ir.op, ir.wc, [&](uint32_t k) {
                            auto it = cand_ix.find(w[k]);
                            if (it == cand_ix.end())
                                return;
                            ValCand7c& vc = cands[it->second];
                            vc.uses.push_back({uint32_t(ir.blk), uint32_t(ir.blk), j, k, false});
                            if (uint32_t(ir.blk) != vc.db)
                                vc.has_xblk = true;
                        });
                    }
                }

                // Epoch-stamped scratch for per-value state-refined liveness & pruned IDF kill fences.
                std::vector<uint32_t> li_ep(nb, 0), lo_ep(nb, 0), bwl_ep(nb, 0), phi_ep(nb, 0), idf_ep(nb, 0),
                    def_ep(nb, 0);
                std::vector<uint64_t> li_buf(nb, 0), lo_buf(nb, 0);
                std::vector<uint32_t> cur_def(nb, 0), phi_id_at(nb, 0);
                std::vector<uint32_t> li_touched, bwl, kill_blks, phi_blks, dfs_stk;
                uint32_t ep = 0;
                uint32_t total_fences_fn = 0;
                constexpr uint32_t kMaxFencesPerFn = 1024u;
                constexpr uint32_t kMaxFencesPerVal = 4u;

                // Precompute whether each block strictly dominates at least one state-split merge block.
                std::vector<uint8_t> dom_has_split(nb, 0);
                for (uint32_t b = 0; b < nb; b++) {
                    if (!is_split_merge[b] || dom.rpo_num[b] < 0)
                        continue;
                    int32_t r = dom.idom[b];
                    while (r >= 0 && !dom_has_split[size_t(r)]) {
                        dom_has_split[size_t(r)] = 1;
                        if (dom.idom[size_t(r)] == r)
                            break;
                        r = dom.idom[size_t(r)];
                    }
                }

                struct PendingFence7c {
                    size_t ci;
                    std::vector<uint32_t> kill_blks;
                    std::vector<uint32_t> phi_blks;
                    std::vector<uint64_t> phi_lm;
                };
                std::vector<PendingFence7c> pending_fences;
                std::vector<uint32_t> split_kill_cnt(nb, 0);
                constexpr uint32_t kMinBatchKills = 8u;

                for (size_t ci = 0; ci < cands.size(); ci++) {
                    const ValCand7c& vc = cands[ci];
                    if (!vc.has_xblk || !dom_has_split[vc.db])
                        continue;
                    ++ep;
                    li_touched.clear();
                    bwl.clear();
                    const uint32_t db = vc.db;
                    for (const UseSite7c& u : vc.uses) {
                        if (u.is_phi) {
                            for (const RevT7& rt : rev_t[u.sb]) {
                                if (rt.p != u.ub)
                                    continue;
                                const uint64_t bit = uint64_t(1) << rt.s_in;
                                if (lo_ep[u.ub] != ep) {
                                    lo_ep[u.ub] = ep;
                                    lo_buf[u.ub] = bit;
                                } else {
                                    lo_buf[u.ub] |= bit;
                                }
                                if (u.ub != db) {
                                    if (li_ep[u.ub] != ep) {
                                        li_ep[u.ub] = ep;
                                        li_buf[u.ub] = bit;
                                        li_touched.push_back(u.ub);
                                        if (bwl_ep[u.ub] != ep) {
                                            bwl_ep[u.ub] = ep;
                                            bwl.push_back(u.ub);
                                        }
                                    } else if ((li_buf[u.ub] & bit) == 0) {
                                        li_buf[u.ub] |= bit;
                                        if (bwl_ep[u.ub] != ep) {
                                            bwl_ep[u.ub] = ep;
                                            bwl.push_back(u.ub);
                                        }
                                    }
                                }
                            }
                        } else if (u.ub != db && in_st[u.ub] != 0) {
                            if (li_ep[u.ub] != ep) {
                                li_ep[u.ub] = ep;
                                li_buf[u.ub] = in_st[u.ub];
                                li_touched.push_back(u.ub);
                                if (bwl_ep[u.ub] != ep) {
                                    bwl_ep[u.ub] = ep;
                                    bwl.push_back(u.ub);
                                }
                            } else if (li_buf[u.ub] != in_st[u.ub]) {
                                li_buf[u.ub] = in_st[u.ub];
                                if (bwl_ep[u.ub] != ep) {
                                    bwl_ep[u.ub] = ep;
                                    bwl.push_back(u.ub);
                                }
                            }
                        }
                    }
                    while (!bwl.empty()) {
                        const uint32_t sb = bwl.back();
                        bwl.pop_back();
                        bwl_ep[sb] = 0;
                        const uint64_t li = li_buf[sb];
                        for (const RevT7& rt : rev_t[sb]) {
                            if ((rt.s_out_mask & li) == 0)
                                continue;
                            const uint64_t bit = uint64_t(1) << rt.s_in;
                            if (lo_ep[rt.p] != ep) {
                                lo_ep[rt.p] = ep;
                                lo_buf[rt.p] = bit;
                            } else {
                                lo_buf[rt.p] |= bit;
                            }
                            if (rt.p != db) {
                                if (li_ep[rt.p] != ep) {
                                    li_ep[rt.p] = ep;
                                    li_buf[rt.p] = bit;
                                    li_touched.push_back(rt.p);
                                    if (bwl_ep[rt.p] != ep) {
                                        bwl_ep[rt.p] = ep;
                                        bwl.push_back(rt.p);
                                    }
                                } else if ((li_buf[rt.p] & bit) == 0) {
                                    li_buf[rt.p] |= bit;
                                    if (bwl_ep[rt.p] != ep) {
                                        bwl_ep[rt.p] = ep;
                                        bwl.push_back(rt.p);
                                    }
                                }
                            }
                        }
                    }

                    // Identify state-split merge blocks where vc is live on some preds and completely state-dead on
                    // others.
                    kill_blks.clear();
                    for (uint32_t m_blk : li_touched) {
                        if (!is_split_merge[m_blk] || m_blk == db || !dom.dominates(int32_t(db), int32_t(m_blk)))
                            continue;
                        const uint64_t lm = li_buf[m_blk];
                        bool has_live_p = false, has_dead_p = false;
                        for (size_t pi = 0; pi < pred[m_blk].size(); pi++) {
                            const uint32_t p = pred[m_blk][pi];
                            if (dom.rpo_num[p] < 0)
                                continue;
                            if ((edge_mask[m_blk][pi] & lm) != 0)
                                has_live_p = true;
                            else if (lo_ep[p] != ep || lo_buf[p] == 0)
                                has_dead_p = true;
                        }
                        if (has_live_p && has_dead_p)
                            kill_blks.push_back(m_blk);
                    }
                    if (kill_blks.empty())
                        continue;

                    // Pruned Iterated Dominance Frontier of kill_blks within dom_subtree(db).
                    phi_blks.clear();
                    bwl.clear();
                    bool ok = true;
                    for (uint32_t kb : kill_blks) {
                        if (pred[kb].size() > 32760u) {
                            ok = false;
                            break;
                        }
                        if (phi_ep[kb] != ep) {
                            phi_ep[kb] = ep;
                            phi_blks.push_back(kb);
                        }
                        if (idf_ep[kb] != ep) {
                            idf_ep[kb] = ep;
                            bwl.push_back(kb);
                        }
                    }
                    while (!bwl.empty() && ok) {
                        const uint32_t d = bwl.back();
                        bwl.pop_back();
                        for (uint32_t f : df[d]) {
                            if (f == db || !dom.dominates(int32_t(db), int32_t(f)) || li_ep[f] != ep || li_buf[f] == 0)
                                continue;
                            if (phi_ep[f] != ep) {
                                if (pred[f].size() < 2 || pred[f].size() > 32760u ||
                                    phi_blks.size() >= kMaxFencesPerVal) {
                                    ok = false;
                                    break;
                                }
                                phi_ep[f] = ep;
                                phi_blks.push_back(f);
                                if (idf_ep[f] != ep) {
                                    idf_ep[f] = ep;
                                    bwl.push_back(f);
                                }
                            }
                        }
                    }
                    if (!ok || phi_blks.empty() || phi_blks.size() > kMaxFencesPerVal)
                        continue;

                    std::sort(phi_blks.begin(), phi_blks.end(),
                              [&](uint32_t a, uint32_t b) { return dom.rpo_num[a] < dom.rpo_num[b]; });
                    std::vector<uint64_t> plm;
                    plm.reserve(phi_blks.size());
                    for (uint32_t f : phi_blks)
                        plm.push_back(li_buf[f]);
                    for (uint32_t kb : kill_blks)
                        split_kill_cnt[kb]++;
                    pending_fences.push_back({ci, kill_blks, phi_blks, std::move(plm)});
                }

                for (const PendingFence7c& pf : pending_fences) {
                    if (total_fences_fn >= kMaxFencesPerFn)
                        break;
                    bool hot_batch = false;
                    for (uint32_t kb : pf.kill_blks) {
                        if (split_kill_cnt[kb] >= kMinBatchKills) {
                            hot_batch = true;
                            break;
                        }
                    }
                    if (!hot_batch)
                        continue;
                    const ValCand7c& vc = cands[pf.ci];
                    const uint32_t db = vc.db;
                    ++ep;
                    for (uint32_t f : pf.phi_blks)
                        phi_ep[f] = ep;
                    for (uint32_t f : pf.phi_blks) {
                        const uint32_t nid = m.id();
                        phi_id_at[f] = nid;
                        dfs_stk.clear();
                        dfs_stk.push_back(f);
                        while (!dfs_stk.empty()) {
                            const uint32_t u = dfs_stk.back();
                            dfs_stk.pop_back();
                            def_ep[u] = ep;
                            cur_def[u] = nid;
                            for (uint32_t ch : dom.dom_kids[u]) {
                                if (phi_ep[ch] != ep)
                                    dfs_stk.push_back(ch);
                            }
                        }
                    }

                    // Emit fence OpPhis at each f in pf.phi_blks.
                    for (size_t fi_p = 0; fi_p < pf.phi_blks.size(); fi_p++) {
                        const uint32_t f = pf.phi_blks[fi_p];
                        const uint64_t lm = pf.phi_lm[fi_p];
                        const uint32_t pwc = uint32_t(3u + 2u * pred[f].size());
                        auto& vec = fence_phis[lbl_ix[f]];
                        vec.push_back((pwc << 16) | spv::OpPhi);
                        vec.push_back(vc.ty);
                        vec.push_back(phi_id_at[f]);
                        for (size_t pi = 0; pi < pred[f].size(); pi++) {
                            const uint32_t p = pred[f][pi];
                            uint32_t iv = 0;
                            if (dom.rpo_num[p] < 0 || (edge_mask[f][pi] & lm) == 0)
                                iv = get_undef7(vc.ty);
                            else
                                iv = (def_ep[p] == ep) ? cur_def[p] : vc.id;
                            vec.push_back(iv);
                            vec.push_back(blk_lbl[p]);
                        }
                    }

                    // Rewrite uses of vc dominated by any fence block.
                    for (const UseSite7c& u : vc.uses) {
                        if (u.ub != db && def_ep[u.ub] == ep)
                            m.code[insts7[u.ix].off + u.opnd] = cur_def[u.ub];
                    }
                    total_fences_fn += uint32_t(pf.phi_blks.size());
                    inserted_any_fence = true;
                }

                for (uint32_t l : blk_lbl)
                    blk_of7c[l] = -1;
            }

            if (inserted_any_fence) {
                std::vector<uint32_t> new_code;
                new_code.reserve(m.code.size() + 2048);
                for (uint32_t j = 0; j < insts7.size(); j++) {
                    const InstRec7c& ir = insts7[j];
                    new_code.insert(new_code.end(), m.code.begin() + ptrdiff_t(ir.off),
                                    m.code.begin() + ptrdiff_t(ir.off + ir.wc));
                    if (auto pit = fence_phis.find(j); pit != fence_phis.end())
                        new_code.insert(new_code.end(), pit->second.begin(), pit->second.end());
                }
                m.code = std::move(new_code);
                rebuild_deco_bits();
            }
        }
    }
}

} // namespace xlat::ir::spv_opt
