// Step 7: Pruned-SSA Function-slot promotion to OpPhi (and write-only Function-slot removal).
#include "spv_opt_internal.h"

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xlat::ir::spv_opt {

void gvn_promote_function_slots(spv::Module& m, GvnModuleInfo& info) {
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
    auto strip_removed_meta = [&](const std::vector<uint8_t>& dropped_ids) {
        spv_opt::strip_removed_meta(m, dropped_ids);
    };
    auto rebuild_deco_bits = [&]() { info.rebuild_deco_bits(m); };

    // 7. Pruned-SSA Function-slot promotion to OpPhi (and write-only Function-slot removal).
    //    Promotes every undecorated Function-scope scalar/composite variable accessed solely via plain OpLoad /
    //    OpStore (including pooled Phi slots from plan_spills!) into pruned SSA OpPhis using exact backward liveness
    //    and Cooper-Harvey-Kennedy dominance frontiers. Variables with any uninitialized or unreachable path are left
    //    untouched.
    [&]() {
        uint32_t priv_u32_loads = 0, priv_u32_stores = 0;
        bool has_fvar7 = false;
        for (size_t i = 0; i < m.code.size();) {
            const uint32_t wc = m.code[i] >> 16;
            const uint16_t op = uint16_t(m.code[i] & 0xffff);
            if (!wc || i + wc > m.code.size())
                break;
            if (op == spv::OpVariable && wc == 4 && m.code[i + 3] == spv::Function) {
                has_fvar7 = true;
            } else if (op == spv::OpLoad && wc == 4) {
                const uint32_t ptr = m.code[i + 3];
                if (ptr < bound && root_var[ptr] == ptr && root_sc[ptr] == spv::Private)
                    priv_u32_loads++;
            } else if (op == spv::OpStore && wc == 3) {
                const uint32_t ptr = m.code[i + 1];
                if (ptr < bound && root_var[ptr] == ptr && root_sc[ptr] == spv::Private)
                    priv_u32_stores++;
            }
            i += wc;
        }
        bool has_priv_u32 = false;
        if (priv_u32_loads >= 2 && priv_u32_stores >= 2) {
            for (size_t i = 0; i < m.globals.size();) {
                const uint32_t wc = m.globals[i] >> 16, op = m.globals[i] & 0xffff;
                if (!wc || i + wc > m.globals.size())
                    break;
                if (op == spv::OpVariable && wc >= 4 && m.globals[i + 3] == spv::Private) {
                    const uint32_t vid = m.globals[i + 2];
                    const uint32_t pty = m.globals[i + 1];
                    const uint32_t pt = pty < bound ? ptr_pointee[pty] : 0u;
                    if (vid < bound && !var_volatile[vid] && pt < bound && ty_kind[pt] == TK_Int && ty_bits[pt] == 32) {
                        has_priv_u32 = true;
                        break;
                    }
                }
                i += wc;
            }
        }
        mod_has_priv_state_cand = has_priv_u32;
        if (!has_fvar7 && !has_priv_u32)
            return;
        struct InstRec {
            size_t off;
            uint32_t wc;
            uint16_t op;
            int32_t blk; // per-function block index (-1 outside blocks)
        };
        std::vector<InstRec> insts;
        insts.reserve(m.code.size() / 4);
        struct FnRange {
            uint32_t inst_begin, inst_end;
        };
        std::vector<FnRange> fn_ranges;
        {
            uint32_t fbeg = 0;
            bool in_f = false;
            for (size_t i = 0; i < m.code.size();) {
                const uint32_t wc = m.code[i] >> 16;
                const uint16_t op = uint16_t(m.code[i] & 0xffff);
                if (!wc || i + wc > m.code.size())
                    break;
                const uint32_t ix = uint32_t(insts.size());
                if (op == spv::OpFunction) {
                    fbeg = ix;
                    in_f = true;
                }
                insts.push_back({i, wc, op, -1});
                if (op == spv::OpFunctionEnd && in_f) {
                    fn_ranges.push_back({fbeg, ix + 1u});
                    in_f = false;
                }
                i += wc;
            }
        }

        std::vector<uint8_t> drop_ix(insts.size(), 0);
        std::vector<uint8_t> drop_id(cur_bound, 0);
        std::vector<uint32_t> alias(cur_bound, 0);
        std::unordered_map<uint32_t, std::vector<uint32_t>> new_phis; // OpLabel inst ix -> raw phi words
        std::unordered_map<uint32_t, uint32_t> undef_by_ty;
        for (size_t i = 0; i < m.globals.size();) {
            const uint32_t wc = m.globals[i] >> 16, op = m.globals[i] & 0xffff;
            if (!wc || i + wc > m.globals.size())
                break;
            if (op == spv::OpUndef && wc == 3)
                undef_by_ty.emplace(m.globals[i + 1], m.globals[i + 2]);
            i += wc;
        }
        auto get_undef = [&](uint32_t ty) -> uint32_t {
            if (auto it = undef_by_ty.find(ty); it != undef_by_ty.end())
                return it->second;
            const uint32_t uid = m.id();
            spv::Module::put(m.globals, spv::OpUndef, {ty, uid});
            undef_by_ty.emplace(ty, uid);
            return uid;
        };
        bool promoted_any = false;
        std::vector<int32_t> blk_of_lbl(cur_bound, -1);

        // Pre-scan module-wide Private variable usage across functions + constant initializers only when at least one
        // non-volatile 32-bit scalar Private variable exists.
        std::vector<int32_t> priv_fn_owner;
        std::vector<uint8_t> priv_has_init;
        std::vector<uint64_t> priv_init_val;
        std::unordered_set<uint32_t> ep_fn_ids;
        if (has_priv_u32) {
            priv_fn_owner.assign(cur_bound, -1); // -1 = unused, >=0 = single fn idx, -2 = multi-fn
            priv_has_init.assign(cur_bound, 0);
            priv_init_val.assign(cur_bound, 0);
            for (size_t i = 0; i < m.globals.size();) {
                const uint32_t wc = m.globals[i] >> 16, op = m.globals[i] & 0xffff;
                if (!wc || i + wc > m.globals.size())
                    break;
                if (op == spv::OpVariable && wc == 5 && m.globals[i + 3] == spv::Private &&
                    m.globals[i + 2] < cur_bound) {
                    uint64_t iv = 0;
                    if (id_is_const(m.globals[i + 4], iv)) {
                        priv_has_init[m.globals[i + 2]] = 1;
                        priv_init_val[m.globals[i + 2]] = iv;
                    }
                }
                i += wc;
            }
            for (size_t fi = 0; fi < fn_ranges.size(); fi++) {
                const FnRange& fr_scan = fn_ranges[fi];
                for (uint32_t j = fr_scan.inst_begin; j < fr_scan.inst_end; j++) {
                    const InstRec& ir = insts[j];
                    const uint32_t* w = &m.code[ir.off];
                    for_each_id_operand(ir.op, ir.wc, [&](uint32_t k) {
                        const uint32_t id = w[k];
                        if (id < bound && root_var[id] == id && root_sc[id] == spv::Private) {
                            if (priv_fn_owner[id] == -1)
                                priv_fn_owner[id] = int32_t(fi);
                            else if (priv_fn_owner[id] != int32_t(fi))
                                priv_fn_owner[id] = -2;
                        }
                    });
                }
            }
            for (size_t i = 0; i < m.entries.size();) {
                const uint32_t wc = m.entries[i] >> 16, op = m.entries[i] & 0xffff;
                if (!wc || i + wc > m.entries.size())
                    break;
                if (op == spv::OpEntryPoint && wc >= 4)
                    ep_fn_ids.insert(m.entries[i + 2]);
                i += wc;
            }
        }

        for (size_t fn_idx = 0; fn_idx < fn_ranges.size(); fn_idx++) {
            const FnRange& fr = fn_ranges[fn_idx];
            const uint32_t fn_id = (fr.inst_begin < insts.size() && insts[fr.inst_begin].wc >= 3)
                                       ? m.code[insts[fr.inst_begin].off + 2]
                                       : 0u;
            const bool is_entry_fn = ep_fn_ids.count(fn_id) != 0;
            std::vector<uint32_t> blk_lbl;
            std::vector<uint32_t> lbl_ix;
            int32_t cur_b = -1;
            for (uint32_t j = fr.inst_begin; j < fr.inst_end; j++) {
                InstRec& ir = insts[j];
                if (ir.op == spv::OpLabel && ir.wc >= 2 && m.code[ir.off + 1] < cur_bound) {
                    cur_b = int32_t(blk_lbl.size());
                    blk_of_lbl[m.code[ir.off + 1]] = cur_b;
                    blk_lbl.push_back(m.code[ir.off + 1]);
                    lbl_ix.push_back(j);
                } else if (ir.op == spv::OpFunctionEnd) {
                    cur_b = -1;
                }
                ir.blk = cur_b;
            }
            const size_t nb = blk_lbl.size();
            if (!nb)
                continue;

            // Deduplicated CFG edges per function.
            std::vector<std::vector<uint32_t>> succ(nb), pred(nb);
            auto add_edge = [&](int32_t from, uint32_t to_lbl) {
                if (from < 0 || to_lbl >= cur_bound)
                    return;
                const int32_t to = blk_of_lbl[to_lbl];
                if (to < 0)
                    return;
                auto& su = succ[size_t(from)];
                if (std::find(su.begin(), su.end(), uint32_t(to)) == su.end()) {
                    su.push_back(uint32_t(to));
                    pred[size_t(to)].push_back(uint32_t(from));
                }
            };
            struct SlotAccess {
                uint32_t ix;
                uint32_t blk;
                uint32_t val; // load rid or store val
                bool is_store;
            };
            struct SlotInfo {
                bool bad = false;
                uint32_t def_ix = 0;
                uint32_t val_ty = 0;
                uint32_t n_loads = 0;
                uint32_t n_stores = 0;
                std::vector<SlotAccess> accesses;
            };
            std::unordered_map<uint32_t, SlotInfo> slots;
            std::vector<uint32_t> slot_order;

            bool switch_on_fvar = false;
            std::unordered_map<uint32_t, uint32_t> load_src_var;
            std::vector<uint32_t> blk_br_cond(nb, 0);
            std::vector<int32_t> blk_br_t(nb, -1), blk_br_f(nb, -1);
            std::unordered_map<uint32_t, int32_t> def_blk_fn;
            std::unordered_map<uint32_t, uint32_t> lnot_of;
            for (uint32_t j = fr.inst_begin; j < fr.inst_end; j++) {
                const InstRec& ir = insts[j];
                const uint32_t* w = &m.code[ir.off];
                if (has_result_id(ir.op) && ir.wc >= 3 && ir.blk >= 0 && ir.op != spv::OpLabel) {
                    def_blk_fn[w[2]] = ir.blk;
                    if (ir.op == spv::OpLogicalNot && ir.wc == 4 && w[2] < cur_bound && !deco_bits[w[2]])
                        lnot_of[w[2]] = w[3];
                }
                if (ir.op == spv::OpVariable && ir.wc == 4 && w[3] == spv::Function && w[2] < cur_bound &&
                    !deco_bits[w[2]] && w[1] < bound && ptr_pointee[w[1]] != 0) {
                    SlotInfo si;
                    si.def_ix = j;
                    si.val_ty = ptr_pointee[w[1]];
                    slots.emplace(w[2], std::move(si));
                    slot_order.push_back(w[2]);
                } else if (ir.op == spv::OpLoad && ir.wc >= 4 && slots.count(w[3])) {
                    load_src_var[w[2]] = w[3];
                } else if (ir.op == spv::OpBranch && ir.wc >= 2) {
                    add_edge(ir.blk, w[1]);
                } else if (ir.op == spv::OpBranchConditional && ir.wc >= 4) {
                    add_edge(ir.blk, w[2]);
                    add_edge(ir.blk, w[3]);
                    if (ir.blk >= 0 && w[2] < cur_bound && w[3] < cur_bound) {
                        blk_br_cond[size_t(ir.blk)] = w[1];
                        blk_br_t[size_t(ir.blk)] = blk_of_lbl[w[2]];
                        blk_br_f[size_t(ir.blk)] = blk_of_lbl[w[3]];
                    }
                } else if (ir.op == spv::OpSwitch && ir.wc >= 3) {
                    if (load_src_var.count(w[1]))
                        switch_on_fvar = true;
                    add_edge(ir.blk, w[2]);
                    const uint32_t sel = w[1];
                    const uint32_t sel_ty = sel < id_type.size() ? id_type[sel] : 0u;
                    const uint32_t lit_w = sel_ty < bound ? int_ty_words[sel_ty] : 1u;
                    const uint32_t step = lit_w + 1u;
                    for (uint32_t k = 3u + lit_w; k < ir.wc; k += step)
                        add_edge(ir.blk, w[k]);
                }
            }

            // Skip outlined shared-body state-machine dispatchers (OpSwitch directly on a Function state variable,
            // which rely on explicit pooled Function-var OpUndef lifetime kills across switch cases).
            if (!slots.empty() && !switch_on_fvar) {
                const SpvDomTree dom = build_dom_tree(nb, succ, pred);

                // Detect correlated predecessor edges `p -> M` where `M` ends in `OpBranchConditional cM Bt Bf`
                // and entering `M` from `p` statically determines `cM`, forcing `M` to branch exclusively to `Bt`
                // or `Bf`. This eliminates phantom live-range extensions at conditional loop backedges (where
                // `if (cond) { phi_var = next; }; if (cond) goto loop_hdr else goto loop_exit;` would otherwise
                // keep all outer-loop OpPhis live across the entire inner loop via the dead false edge).
                auto canon_cond = [&](uint32_t c, bool& neg) -> uint32_t {
                    neg = false;
                    for (int step = 0; step < 4; step++) {
                        auto it = lnot_of.find(c);
                        if (it == lnot_of.end())
                            break;
                        c = it->second;
                        neg = !neg;
                    }
                    return c;
                };
                std::vector<uint8_t> has_corr_pred(nb, 0);
                std::vector<std::vector<int32_t>> forced_succ(nb);
                for (uint32_t m_blk : dom.order) {
                    if (!blk_br_cond[m_blk] || blk_br_t[m_blk] < 0 || blk_br_f[m_blk] < 0 ||
                        blk_br_t[m_blk] == blk_br_f[m_blk] || pred[m_blk].size() < 2)
                        continue;
                    bool neg_m = false;
                    const uint32_t c_m = canon_cond(blk_br_cond[m_blk], neg_m);
                    for (size_t pi = 0; pi < pred[m_blk].size(); pi++) {
                        const uint32_t p = pred[m_blk][pi];
                        if (dom.rpo_num[p] < 0)
                            continue;
                        int32_t forced = -1;
                        // Case A: direct edge p -> m_blk where p branches on the same canonical condition.
                        if (blk_br_cond[p] && blk_br_t[p] >= 0 && blk_br_f[p] >= 0 && blk_br_t[p] != blk_br_f[p]) {
                            bool neg_p = false;
                            if (canon_cond(blk_br_cond[p], neg_p) == c_m) {
                                if (blk_br_t[p] == int32_t(m_blk)) {
                                    const bool cm_val = !neg_p;
                                    forced = (cm_val ^ neg_m) ? blk_br_t[m_blk] : blk_br_f[m_blk];
                                } else if (blk_br_f[p] == int32_t(m_blk)) {
                                    const bool cm_val = neg_p;
                                    forced = (cm_val ^ neg_m) ? blk_br_t[m_blk] : blk_br_f[m_blk];
                                }
                            }
                        }
                        // Case B: p lies inside a single-entry arm of a dominating branch on c_m.
                        if (forced < 0) {
                            uint32_t cur = p;
                            for (int hop = 0; hop < 16 && cur != 0; hop++) {
                                const int32_t h = dom.idom[cur];
                                if (h < 0 || int32_t(cur) == h)
                                    break;
                                if (pred[cur].size() == 1 && pred[cur][0] == uint32_t(h) && blk_br_cond[size_t(h)] &&
                                    blk_br_t[size_t(h)] >= 0 && blk_br_f[size_t(h)] >= 0 &&
                                    blk_br_t[size_t(h)] != blk_br_f[size_t(h)]) {
                                    bool neg_h = false;
                                    if (canon_cond(blk_br_cond[size_t(h)], neg_h) == c_m) {
                                        const bool cm_val = (blk_br_t[size_t(h)] == int32_t(cur)) ? !neg_h : neg_h;
                                        forced = (cm_val ^ neg_m) ? blk_br_t[m_blk] : blk_br_f[m_blk];
                                        break;
                                    }
                                }
                                if (h == dom.idom[m_blk])
                                    break;
                                cur = uint32_t(h);
                            }
                        }
                        if (forced >= 0) {
                            if (forced_succ[m_blk].empty())
                                forced_succ[m_blk].assign(pred[m_blk].size(), -1);
                            forced_succ[m_blk][pi] = forced;
                            has_corr_pred[m_blk] = 1;
                        }
                    }
                }

                for (uint32_t j = fr.inst_begin; j < fr.inst_end; j++) {
                    const InstRec& ir = insts[j];
                    const uint32_t* w = &m.code[ir.off];
                    for_each_id_operand(ir.op, ir.wc, [&](uint32_t k) {
                        const uint32_t id = w[k];
                        auto it = slots.find(id);
                        if (it == slots.end())
                            return;
                        SlotInfo& s = it->second;
                        if (ir.blk < 0 || dom.rpo_num[size_t(ir.blk)] < 0) {
                            s.bad = true;
                        } else if (ir.op == spv::OpLoad && k == 3 && ir.wc == 4 && w[2] < cur_bound &&
                                   !deco_bits[w[2]] && w[1] == s.val_ty) {
                            s.accesses.push_back({j, uint32_t(ir.blk), w[2], false});
                            s.n_loads++;
                        } else if (ir.op == spv::OpStore && k == 1 && ir.wc == 3) {
                            s.accesses.push_back({j, uint32_t(ir.blk), w[2], true});
                            s.n_stores++;
                        } else {
                            s.bad = true;
                        }
                    });
                }

                // State-partitioned Function-slot coalescing (pre-mem2reg):
                // When a function routes structured control flow through a single-function scalar integer state
                // variable S (e.g. a Private or Function branch-routing scalar written exclusively with integer
                // constants or OpSelect(c, k1, k2) of constants), mutually exclusive landing pads often hold
                // separate sets of Function Phi slots that are never simultaneously live on any reachable
                // (block, S) pair. Coalescing non-interfering slots of identical pointer type BEFORE pruned-SSA
                // promotion collapses N parallel OpPhi cascades into 1 without altering runtime semantics.
                if (slots.size() >= 2 && nb >= 4 && nb <= 16384u) {
                    bool any_merge = false;
                    for (size_t b = 0; b < nb; b++) {
                        if (pred[b].size() >= 2) {
                            any_merge = true;
                            break;
                        }
                    }
                    bool any_fn_u32_state_cand = false;
                    if (any_merge && !has_priv_u32) {
                        for (uint32_t sid : slot_order) {
                            const SlotInfo& s = slots[sid];
                            if (!s.bad && s.n_loads >= 2 && s.n_stores >= 2 && s.val_ty < bound &&
                                ty_kind[s.val_ty] == TK_Int && ty_bits[s.val_ty] == 32) {
                                any_fn_u32_state_cand = true;
                                break;
                            }
                        }
                    }
                    if (!any_merge || (!has_priv_u32 && !any_fn_u32_state_cand))
                        goto skip_state_slot_coalesce;
                    {
                        struct StateCand {
                            uint32_t var_id = 0;
                            bool is_priv = false;
                            bool bad = false;
                            uint32_t n_loads = 0;
                            uint32_t n_stores = 0;
                        };
                        std::unordered_map<uint32_t, StateCand> scands;
                        std::unordered_map<uint32_t, uint32_t> def_ix_s;
                        for (uint32_t j = fr.inst_begin; j < fr.inst_end; j++) {
                            const InstRec& ir = insts[j];
                            const uint32_t* w = &m.code[ir.off];
                            if (ir.op == spv::OpSelect && ir.wc == 6 && ir.blk >= 0)
                                def_ix_s[w[2]] = j;
                        }
                        // Pre-register eligible Function u32 slots directly from `slots` (avoids per-operand hash
                        // lookups).
                        for (uint32_t sid : slot_order) {
                            const SlotInfo& s = slots[sid];
                            if (!s.bad && s.n_loads >= 2 && s.n_stores >= 2 && s.val_ty < bound &&
                                ty_kind[s.val_ty] == TK_Int && ty_bits[s.val_ty] == 32) {
                                StateCand sc{sid, false, false, 0, 0};
                                for (const SlotAccess& a : s.accesses) {
                                    if (!a.is_store) {
                                        if (a.val < cur_bound && !deco_bits[a.val])
                                            sc.n_loads++;
                                        else {
                                            sc.bad = true;
                                            break;
                                        }
                                    } else {
                                        uint64_t kv = 0;
                                        bool ok_val = id_is_const(a.val, kv);
                                        if (!ok_val) {
                                            if (auto dit = def_ix_s.find(a.val); dit != def_ix_s.end()) {
                                                const InstRec& dir = insts[dit->second];
                                                const uint32_t* dw = &m.code[dir.off];
                                                uint64_t k1 = 0, k2 = 0;
                                                if (id_is_const(dw[4], k1) && id_is_const(dw[5], k2))
                                                    ok_val = true;
                                            }
                                        }
                                        if (ok_val)
                                            sc.n_stores++;
                                        else {
                                            sc.bad = true;
                                            break;
                                        }
                                    }
                                }
                                if (!sc.bad && sc.n_loads >= 2 && sc.n_stores >= 2)
                                    scands.emplace(sid, sc);
                            }
                        }
                        // Scan Private u32 candidates only when at least one exists in the module.
                        if (has_priv_u32) {
                            for (uint32_t j = fr.inst_begin; j < fr.inst_end; j++) {
                                const InstRec& ir = insts[j];
                                const uint32_t* w = &m.code[ir.off];
                                for_each_id_operand(ir.op, ir.wc, [&](uint32_t k) {
                                    const uint32_t id = w[k];
                                    if (id >= bound || root_var[id] != id || root_sc[id] != spv::Private ||
                                        priv_fn_owner[id] != int32_t(fn_idx) || var_volatile[id])
                                        return;
                                    auto it = scands.find(id);
                                    if (it == scands.end()) {
                                        const uint32_t pty = var_ptr_ty[id];
                                        const uint32_t pt = pty < bound ? ptr_pointee[pty] : 0u;
                                        if (pt >= bound || ty_kind[pt] != TK_Int || ty_bits[pt] != 32)
                                            return;
                                        it = scands.emplace(id, StateCand{id, true, false, 0, 0}).first;
                                    }
                                    StateCand& sc = it->second;
                                    if (sc.bad)
                                        return;
                                    if (ir.blk < 0) {
                                        sc.bad = true;
                                        return;
                                    }
                                    if (ir.op == spv::OpLoad && k == 3 && ir.wc == 4 && w[2] < cur_bound &&
                                        !deco_bits[w[2]]) {
                                        sc.n_loads++;
                                    } else if (ir.op == spv::OpStore && k == 1 && ir.wc == 3) {
                                        const uint32_t val = w[2];
                                        uint64_t kv = 0;
                                        bool ok_val = id_is_const(val, kv);
                                        if (!ok_val) {
                                            if (auto dit = def_ix_s.find(val); dit != def_ix_s.end()) {
                                                const InstRec& dir = insts[dit->second];
                                                const uint32_t* dw = &m.code[dir.off];
                                                uint64_t k1 = 0, k2 = 0;
                                                if (id_is_const(dw[4], k1) && id_is_const(dw[5], k2))
                                                    ok_val = true;
                                            }
                                        }
                                        if (ok_val)
                                            sc.n_stores++;
                                        else
                                            sc.bad = true;
                                    } else {
                                        sc.bad = true;
                                    }
                                });
                            }
                        }

                        uint32_t state_var = 0;
                        bool state_is_priv = false;
                        uint32_t best_score = 0;
                        for (const auto& [vid, sc] : scands) {
                            if (sc.bad || sc.n_loads < 2 || sc.n_stores < 2)
                                continue;
                            const uint32_t score = sc.n_loads * 4u + sc.n_stores;
                            if (score > best_score || (score == best_score && vid < state_var)) {
                                best_score = score;
                                state_var = vid;
                                state_is_priv = sc.is_priv;
                            }
                        }

                        if (state_var != 0) {
                            for (uint32_t j = fr.inst_begin; j < fr.inst_end; j++) {
                                const InstRec& ir = insts[j];
                                const uint32_t* w = &m.code[ir.off];
                                if (has_result_id(ir.op) && ir.wc >= 3 && ir.blk >= 0 && ir.op != spv::OpLabel)
                                    def_ix_s[w[2]] = j;
                            }
                            // Collect distinct constant values written to state_var (bit 0 reserved for unknown initial
                            // state when uninitialized or non-entry Private).
                            std::unordered_map<uint64_t, uint8_t> val_to_bit;
                            std::vector<uint64_t> bit_to_val;
                            std::vector<uint8_t> bit_is_known;
                            const bool has_exact_init =
                                state_is_priv && is_entry_fn && state_var < cur_bound && priv_has_init[state_var];
                            const bool need_unknown = !has_exact_init && (is_entry_fn || !state_is_priv);
                            if (need_unknown) {
                                bit_to_val.push_back(0);
                                bit_is_known.push_back(0);
                            }
                            auto intern_state = [&](uint64_t v) -> int {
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
                            bool states_ok = true;
                            if (has_exact_init)
                                states_ok = intern_state(priv_init_val[state_var]) >= 0;
                            for (uint32_t j = fr.inst_begin; j < fr.inst_end && states_ok; j++) {
                                const InstRec& ir = insts[j];
                                if (ir.op != spv::OpStore || ir.wc != 3 || m.code[ir.off + 1] != state_var)
                                    continue;
                                const uint32_t val = m.code[ir.off + 2];
                                uint64_t kv = 0;
                                if (id_is_const(val, kv)) {
                                    if (intern_state(kv) < 0)
                                        states_ok = false;
                                } else {
                                    const InstRec& dir = insts[def_ix_s[val]];
                                    uint64_t k1 = 0, k2 = 0;
                                    id_is_const(m.code[dir.off + 4], k1);
                                    id_is_const(m.code[dir.off + 5], k2);
                                    if (intern_state(k1) < 0 || intern_state(k2) < 0)
                                        states_ok = false;
                                }
                            }
                            const uint32_t n_states = uint32_t(bit_to_val.size());
                            if (states_ok && n_states >= 2 && n_states <= 64) {
                                // Precompute block instruction spans [blk_beg, blk_end).
                                std::vector<uint32_t> blk_beg(nb), blk_end(nb);
                                for (size_t b = 0; b < nb; b++) {
                                    blk_beg[b] = lbl_ix[b];
                                    blk_end[b] =
                                        (b + 1 < nb) ? lbl_ix[b + 1] : (fr.inst_end > 0 ? fr.inst_end - 1u : 0u);
                                }

                                // Evaluate a boolean condition ID in block `b` given per-load state bitmasks in `b`
                                // (plus optional override `cur_sv` for loads reading the post-store current state).
                                struct SLoadRec {
                                    uint32_t rid;
                                    uint64_t mask;
                                    bool is_cur;
                                };
                                auto eval_cond_s = [&](uint32_t cid, const std::vector<SLoadRec>& sloads,
                                                       int cur_sv) -> int8_t {
                                    auto rec = [&](auto&& self, uint32_t v, int depth) -> int8_t {
                                        if (depth > 8)
                                            return -1;
                                        uint64_t kv = 0;
                                        if (id_is_const(v, kv))
                                            return kv ? 1 : 0;
                                        auto dit = def_ix_s.find(v);
                                        if (dit == def_ix_s.end())
                                            return -1;
                                        const InstRec& dir = insts[dit->second];
                                        const uint32_t* dw = &m.code[dir.off];
                                        if ((dir.op == spv::OpIEqual || dir.op == spv::OpINotEqual) && dir.wc == 5) {
                                            const uint32_t a = dw[3], c = dw[4];
                                            uint64_t cv = 0;
                                            uint32_t lid = 0;
                                            if (id_is_const(c, cv))
                                                lid = a;
                                            else if (id_is_const(a, cv))
                                                lid = c;
                                            else
                                                return -1;
                                            for (const SLoadRec& sl : sloads) {
                                                if (sl.rid != lid)
                                                    continue;
                                                const uint64_t lm =
                                                    (sl.is_cur && cur_sv >= 0) ? (uint64_t(1) << cur_sv) : sl.mask;
                                                if (need_unknown && (lm & 1ull))
                                                    return -1;
                                                auto vit = val_to_bit.find(cv);
                                                int8_t eq = -1;
                                                if (vit == val_to_bit.end()) {
                                                    eq = 0;
                                                } else {
                                                    const uint64_t cbit = uint64_t(1) << vit->second;
                                                    if (lm == cbit)
                                                        eq = 1;
                                                    else if ((lm & cbit) == 0)
                                                        eq = 0;
                                                }
                                                if (eq < 0)
                                                    return -1;
                                                return (dir.op == spv::OpIEqual) ? eq : int8_t(1 - eq);
                                            }
                                            return -1;
                                        }
                                        if (dir.op == spv::OpLogicalNot && dir.wc == 4) {
                                            const int8_t x = self(self, dw[3], depth + 1);
                                            return x < 0 ? -1 : int8_t(1 - x);
                                        }
                                        if (dir.op == spv::OpLogicalOr && dir.wc == 5) {
                                            const int8_t x = self(self, dw[3], depth + 1);
                                            if (x == 1)
                                                return 1;
                                            const int8_t y = self(self, dw[4], depth + 1);
                                            if (y == 1)
                                                return 1;
                                            return (x == 0 && y == 0) ? 0 : -1;
                                        }
                                        if (dir.op == spv::OpLogicalAnd && dir.wc == 5) {
                                            const int8_t x = self(self, dw[3], depth + 1);
                                            if (x == 0)
                                                return 0;
                                            const int8_t y = self(self, dw[4], depth + 1);
                                            if (y == 0)
                                                return 0;
                                            return (x == 1 && y == 1) ? 1 : -1;
                                        }
                                        return -1;
                                    };
                                    return rec(rec, cid, 0);
                                };

                                // Simulate one (block b, input state bit s_in) -> outgoing (sb, out_mask) pairs.
                                std::vector<SLoadRec> sloads_tmp;
                                auto sim_blk_state = [&](uint32_t b, uint8_t s_in,
                                                         std::vector<std::pair<uint32_t, uint64_t>>& out_edges) {
                                    out_edges.clear();
                                    sloads_tmp.clear();
                                    uint64_t cur_mask = uint64_t(1) << s_in;
                                    uint32_t sel_c = 0;
                                    uint64_t sel_t_mask = 0, sel_f_mask = 0;
                                    bool has_cur_loads = false;
                                    uint32_t term_ix = blk_beg[b];
                                    for (uint32_t j = blk_beg[b]; j < blk_end[b]; j++) {
                                        const InstRec& ir = insts[j];
                                        const uint32_t* w = &m.code[ir.off];
                                        term_ix = j;
                                        if (ir.op == spv::OpLoad && ir.wc == 4 && w[3] == state_var) {
                                            sloads_tmp.push_back({w[2], cur_mask, true});
                                            has_cur_loads = true;
                                        } else if (ir.op == spv::OpStore && ir.wc == 3 && w[1] == state_var) {
                                            for (SLoadRec& sl : sloads_tmp)
                                                sl.is_cur = false;
                                            has_cur_loads = false;
                                            uint64_t kv = 0;
                                            if (id_is_const(w[2], kv)) {
                                                cur_mask = uint64_t(1) << val_to_bit[kv];
                                                sel_c = 0;
                                            } else {
                                                const InstRec& dir = insts[def_ix_s[w[2]]];
                                                const uint32_t* dw = &m.code[dir.off];
                                                uint64_t k1 = 0, k2 = 0;
                                                id_is_const(dw[4], k1);
                                                id_is_const(dw[5], k2);
                                                sel_c = dw[3];
                                                sel_t_mask = uint64_t(1) << val_to_bit[k1];
                                                sel_f_mask = uint64_t(1) << val_to_bit[k2];
                                                cur_mask = sel_t_mask | sel_f_mask;
                                            }
                                        }
                                    }
                                    if (succ[b].empty())
                                        return;
                                    if (blk_br_cond[b] && blk_br_t[b] >= 0 && blk_br_f[b] >= 0 &&
                                        blk_br_t[b] != blk_br_f[b]) {
                                        uint64_t mask_t = 0, mask_f = 0;
                                        bool matched_sel = false;
                                        if (sel_c != 0) {
                                            bool neg_b = false, neg_s = false;
                                            if (canon_cond(blk_br_cond[b], neg_b) == canon_cond(sel_c, neg_s)) {
                                                matched_sel = true;
                                                mask_t = (neg_b == neg_s) ? sel_t_mask : sel_f_mask;
                                                mask_f = (neg_b == neg_s) ? sel_f_mask : sel_t_mask;
                                            }
                                        }
                                        if (!matched_sel) {
                                            if (has_cur_loads) {
                                                uint64_t rem = cur_mask;
                                                while (rem) {
                                                    const int sv = __builtin_ctzll(rem);
                                                    rem &= rem - 1ull;
                                                    const int8_t ev = eval_cond_s(blk_br_cond[b], sloads_tmp, sv);
                                                    if (ev != 0)
                                                        mask_t |= (uint64_t(1) << sv);
                                                    if (ev != 1)
                                                        mask_f |= (uint64_t(1) << sv);
                                                }
                                            } else {
                                                const int8_t ev = eval_cond_s(blk_br_cond[b], sloads_tmp, -1);
                                                if (ev != 0)
                                                    mask_t = cur_mask;
                                                if (ev != 1)
                                                    mask_f = cur_mask;
                                            }
                                        }
                                        if (mask_t && dom.rpo_num[size_t(blk_br_t[b])] >= 0)
                                            out_edges.push_back({uint32_t(blk_br_t[b]), mask_t});
                                        if (mask_f && dom.rpo_num[size_t(blk_br_f[b])] >= 0)
                                            out_edges.push_back({uint32_t(blk_br_f[b]), mask_f});
                                        return;
                                    }
                                    const InstRec& tir = insts[term_ix];
                                    if (tir.op == spv::OpSwitch && tir.wc >= 3) {
                                        const uint32_t* tw = &m.code[tir.off];
                                        const uint32_t sel = tw[1];
                                        bool found_sw = false;
                                        for (const SLoadRec& sl : sloads_tmp) {
                                            if (sl.rid != sel)
                                                continue;
                                            found_sw = true;
                                            const uint32_t sel_ty = sel < id_type.size() ? id_type[sel] : 0u;
                                            const uint32_t lit_w = sel_ty < bound ? int_ty_words[sel_ty] : 1u;
                                            const uint32_t step = lit_w + 1u;
                                            std::unordered_map<uint32_t, uint64_t> tgt_masks;
                                            uint64_t rem = sl.is_cur ? cur_mask : sl.mask;
                                            while (rem) {
                                                const int sv = __builtin_ctzll(rem);
                                                rem &= rem - 1ull;
                                                const uint64_t out_m = sl.is_cur ? (uint64_t(1) << sv) : cur_mask;
                                                if (!bit_is_known[size_t(sv)]) {
                                                    for (uint32_t sb : succ[b])
                                                        if (dom.rpo_num[sb] >= 0)
                                                            tgt_masks[sb] |= out_m;
                                                } else {
                                                    uint32_t chosen_lbl = tw[2];
                                                    for (uint32_t k = 3u; k + lit_w < tir.wc; k += step) {
                                                        const uint64_t lit =
                                                            lit_w == 1
                                                                ? uint64_t(tw[k])
                                                                : (uint64_t(tw[k]) | (uint64_t(tw[k + 1]) << 32));
                                                        if (lit == bit_to_val[size_t(sv)]) {
                                                            chosen_lbl = tw[k + lit_w];
                                                            break;
                                                        }
                                                    }
                                                    if (chosen_lbl < cur_bound && blk_of_lbl[chosen_lbl] >= 0) {
                                                        const uint32_t sb = uint32_t(blk_of_lbl[chosen_lbl]);
                                                        if (dom.rpo_num[sb] >= 0)
                                                            tgt_masks[sb] |= out_m;
                                                    }
                                                }
                                            }
                                            for (const auto& [sb, om] : tgt_masks)
                                                out_edges.push_back({sb, om});
                                            break;
                                        }
                                        if (found_sw)
                                            return;
                                    }
                                    for (uint32_t sb : succ[b])
                                        if (dom.rpo_num[sb] >= 0)
                                            out_edges.push_back({sb, cur_mask});
                                };

                                // Forward fixed-point reachability over (block, state_bit).
                                std::vector<uint64_t> in_st(nb, 0), done_st(nb, 0);
                                if (has_exact_init)
                                    in_st[0] = uint64_t(1) << val_to_bit[priv_init_val[state_var]];
                                else if (need_unknown)
                                    in_st[0] = 1ull;
                                else
                                    in_st[0] = (n_states == 64u) ? ~uint64_t(0) : ((uint64_t(1) << n_states) - 1ull);

                                struct RevTrans {
                                    uint32_t p;
                                    uint8_t s_in;
                                    uint64_t s_out_mask;
                                };
                                std::vector<std::vector<RevTrans>> rev_trans(nb);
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
                                        sim_blk_state(b, sv, out_tmp);
                                        for (const auto& [sb, om] : out_tmp) {
                                            rev_trans[sb].push_back({b, sv, om});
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

                                // Sparse per-slot state-refined backward liveness & intra-block access summary.
                                struct BlkMask {
                                    uint32_t b;
                                    uint64_t mask;
                                };
                                struct BlkStore {
                                    uint32_t b;
                                    uint32_t first_st_ix;
                                    uint32_t last_st_val;
                                };
                                struct BlkLoad {
                                    uint32_t b;
                                    uint32_t last_ld_ix;
                                };
                                struct SlotSummary {
                                    uint32_t sid;
                                    uint32_t val_ty;
                                    uint32_t popcnt;
                                    std::vector<BlkMask> live_in;
                                    std::vector<BlkMask> live_out;
                                    std::vector<BlkStore> stores;
                                    std::vector<BlkLoad> loads;
                                };
                                std::vector<SlotSummary> summaries;
                                summaries.reserve(slot_order.size());

                                std::vector<uint32_t> st_blk_ep(nb, 0), li_ep(nb, 0), lo_ep(nb, 0), bwl_ep(nb, 0);
                                std::vector<uint64_t> li_buf(nb, 0), lo_buf(nb, 0);
                                std::vector<uint32_t> li_touched, lo_touched, bwl;
                                uint32_t ep = 0;
                                for (uint32_t sid : slot_order) {
                                    if (sid == state_var)
                                        continue;
                                    const SlotInfo& s = slots[sid];
                                    if (s.bad || s.n_loads == 0 || s.n_stores == 0)
                                        continue;
                                    ++ep;
                                    li_touched.clear();
                                    lo_touched.clear();
                                    bwl.clear();
                                    SlotSummary ss;
                                    ss.sid = sid;
                                    ss.val_ty = s.val_ty;
                                    ss.popcnt = 0;
                                    uint32_t prev_b = ~0u;
                                    for (const SlotAccess& a : s.accesses) {
                                        const uint32_t b = a.blk;
                                        const bool first_in_b = (b != prev_b);
                                        prev_b = b;
                                        if (first_in_b && !a.is_store && in_st[b] != 0) {
                                            if (li_ep[b] != ep) {
                                                li_ep[b] = ep;
                                                li_buf[b] = in_st[b];
                                                li_touched.push_back(b);
                                                bwl_ep[b] = ep;
                                                bwl.push_back(b);
                                            }
                                        }
                                        if (a.is_store) {
                                            st_blk_ep[b] = ep;
                                            if (ss.stores.empty() || ss.stores.back().b != b)
                                                ss.stores.push_back({b, a.ix, a.val});
                                            else
                                                ss.stores.back().last_st_val = a.val;
                                        } else {
                                            if (ss.loads.empty() || ss.loads.back().b != b)
                                                ss.loads.push_back({b, a.ix});
                                            else
                                                ss.loads.back().last_ld_ix = a.ix;
                                        }
                                    }
                                    while (!bwl.empty()) {
                                        const uint32_t sb = bwl.back();
                                        bwl.pop_back();
                                        bwl_ep[sb] = 0;
                                        const uint64_t li = li_buf[sb];
                                        for (const RevTrans& rt : rev_trans[sb]) {
                                            if ((rt.s_out_mask & li) == 0)
                                                continue;
                                            const uint64_t bit = uint64_t(1) << rt.s_in;
                                            if (lo_ep[rt.p] != ep) {
                                                lo_ep[rt.p] = ep;
                                                lo_buf[rt.p] = bit;
                                                lo_touched.push_back(rt.p);
                                            } else {
                                                lo_buf[rt.p] |= bit;
                                            }
                                            if (st_blk_ep[rt.p] != ep) {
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
                                    std::sort(li_touched.begin(), li_touched.end());
                                    std::sort(lo_touched.begin(), lo_touched.end());
                                    ss.live_in.reserve(li_touched.size());
                                    for (uint32_t b : li_touched) {
                                        ss.live_in.push_back({b, li_buf[b]});
                                        ss.popcnt += uint32_t(__builtin_popcountll(li_buf[b]));
                                    }
                                    ss.live_out.reserve(lo_touched.size());
                                    for (uint32_t b : lo_touched)
                                        ss.live_out.push_back({b, lo_buf[b]});
                                    summaries.push_back(std::move(ss));
                                }

                                // Greedy state-partitioned coloring per value type (largest state-live-in count first).
                                std::sort(summaries.begin(), summaries.end(),
                                          [](const SlotSummary& a, const SlotSummary& b) {
                                              if (a.val_ty != b.val_ty)
                                                  return a.val_ty < b.val_ty;
                                              if (a.popcnt != b.popcnt)
                                                  return a.popcnt > b.popcnt;
                                              return a.sid < b.sid;
                                          });

                                auto find_mask = [](const std::vector<BlkMask>& v, uint32_t b) -> uint64_t {
                                    auto it = std::lower_bound(v.begin(), v.end(), b,
                                                               [](const BlkMask& e, uint32_t k) { return e.b < k; });
                                    return (it != v.end() && it->b == b) ? it->mask : 0ull;
                                };
                                auto find_store = [](const std::vector<BlkStore>& v, uint32_t b) -> const BlkStore* {
                                    auto it = std::lower_bound(v.begin(), v.end(), b,
                                                               [](const BlkStore& e, uint32_t k) { return e.b < k; });
                                    return (it != v.end() && it->b == b) ? &(*it) : nullptr;
                                };
                                auto find_load = [](const std::vector<BlkLoad>& v, uint32_t b) -> const BlkLoad* {
                                    auto it = std::lower_bound(v.begin(), v.end(), b,
                                                               [](const BlkLoad& e, uint32_t k) { return e.b < k; });
                                    return (it != v.end() && it->b == b) ? &(*it) : nullptr;
                                };
                                auto merge_masks = [](std::vector<BlkMask>& dst, const std::vector<BlkMask>& src) {
                                    std::vector<BlkMask> out;
                                    out.reserve(dst.size() + src.size());
                                    size_t i = 0, j = 0;
                                    while (i < dst.size() && j < src.size()) {
                                        if (dst[i].b < src[j].b)
                                            out.push_back(dst[i++]);
                                        else if (src[j].b < dst[i].b)
                                            out.push_back(src[j++]);
                                        else {
                                            out.push_back({dst[i].b, dst[i].mask | src[j].mask});
                                            i++;
                                            j++;
                                        }
                                    }
                                    while (i < dst.size())
                                        out.push_back(dst[i++]);
                                    while (j < src.size())
                                        out.push_back(src[j++]);
                                    dst = std::move(out);
                                };
                                auto compatible = [&](const SlotSummary& bin, const SlotSummary& x) -> bool {
                                    // Only coalesce slots that actually share at least one reachable block where both
                                    // are live-in on disjoint states (or share a block storing the identical value);
                                    // merging unrelated sequential slots in disjoint CFG regions can inflate
                                    // dominance-frontier Phis.
                                    bool has_shared_disjoint = false;
                                    {
                                        size_t i = 0, j = 0;
                                        while (i < bin.live_in.size() && j < x.live_in.size()) {
                                            if (bin.live_in[i].b < x.live_in[j].b)
                                                i++;
                                            else if (x.live_in[j].b < bin.live_in[i].b)
                                                j++;
                                            else {
                                                if (bin.live_in[i].mask & x.live_in[j].mask)
                                                    return false;
                                                has_shared_disjoint = true;
                                                i++;
                                                j++;
                                            }
                                        }
                                    }
                                    bool has_shared_same_store = false;
                                    for (const BlkStore& xs : x.stores) {
                                        if (in_st[xs.b] == 0)
                                            continue;
                                        if (const BlkStore* bs = find_store(bin.stores, xs.b)) {
                                            if (find_load(bin.loads, xs.b) || find_load(x.loads, xs.b) ||
                                                bs->last_st_val != xs.last_st_val)
                                                return false;
                                            has_shared_same_store = true;
                                        } else {
                                            if (find_mask(bin.live_out, xs.b) != 0)
                                                return false;
                                            if (const BlkLoad* bl = find_load(bin.loads, xs.b)) {
                                                if (bl->last_ld_ix >= xs.first_st_ix)
                                                    return false;
                                            }
                                        }
                                    }
                                    if (!has_shared_disjoint && !has_shared_same_store)
                                        return false;
                                    for (const BlkStore& bs : bin.stores) {
                                        if (in_st[bs.b] == 0)
                                            continue;
                                        if (find_store(x.stores, bs.b))
                                            continue;
                                        if (find_mask(x.live_out, bs.b) != 0)
                                            return false;
                                        if (const BlkLoad* xl = find_load(x.loads, bs.b)) {
                                            if (xl->last_ld_ix >= bs.first_st_ix)
                                                return false;
                                        }
                                    }
                                    return true;
                                };

                                std::vector<SlotSummary> bins;
                                uint32_t cur_ty = ~0u;
                                std::unordered_set<uint32_t> merged_rep_slots;
                                for (SlotSummary& cand : summaries) {
                                    if (cand.val_ty != cur_ty) {
                                        bins.clear();
                                        cur_ty = cand.val_ty;
                                    }
                                    bool placed = false;
                                    const size_t max_scan = std::min<size_t>(bins.size(), 512u);
                                    for (size_t bi = 0; bi < max_scan; bi++) {
                                        SlotSummary& bin = bins[bi];
                                        if (!compatible(bin, cand))
                                            continue;
                                        // Merge cand into bin!
                                        SlotInfo& rep_s = slots[bin.sid];
                                        SlotInfo& src_s = slots[cand.sid];
                                        for (const SlotAccess& a : src_s.accesses) {
                                            if (a.is_store && in_st[a.blk] != 0 &&
                                                find_store(bin.stores, a.blk) != nullptr) {
                                                // Same-block identical-value store already emitted by bin: drop
                                                // duplicate!
                                                drop_ix[a.ix] = 1;
                                            } else {
                                                rep_s.accesses.push_back(a);
                                                if (a.is_store)
                                                    rep_s.n_stores++;
                                                else
                                                    rep_s.n_loads++;
                                            }
                                        }
                                        merged_rep_slots.insert(bin.sid);
                                        alias[cand.sid] = bin.sid;
                                        drop_ix[src_s.def_ix] = 1;
                                        drop_id[cand.sid] = 1;
                                        src_s.bad = true;
                                        promoted_any = true;

                                        // Update bin summaries for subsequent candidates.
                                        merge_masks(bin.live_in, cand.live_in);
                                        merge_masks(bin.live_out, cand.live_out);
                                        for (const BlkStore& xs : cand.stores) {
                                            if (!find_store(bin.stores, xs.b))
                                                bin.stores.push_back(xs);
                                        }
                                        std::sort(bin.stores.begin(), bin.stores.end(),
                                                  [](const BlkStore& a, const BlkStore& b) { return a.b < b.b; });
                                        for (const BlkLoad& xl : cand.loads) {
                                            auto it =
                                                std::lower_bound(bin.loads.begin(), bin.loads.end(), xl.b,
                                                                 [](const BlkLoad& e, uint32_t k) { return e.b < k; });
                                            if (it != bin.loads.end() && it->b == xl.b)
                                                it->last_ld_ix = std::max(it->last_ld_ix, xl.last_ld_ix);
                                            else
                                                bin.loads.insert(it, xl);
                                        }
                                        placed = true;
                                        break;
                                    }
                                    if (!placed && bins.size() < 512u)
                                        bins.push_back(std::move(cand));
                                }
                                for (uint32_t rsid : merged_rep_slots) {
                                    auto& acc = slots[rsid].accesses;
                                    std::sort(acc.begin(), acc.end(),
                                              [](const SlotAccess& a, const SlotAccess& b) { return a.ix < b.ix; });
                                }
                            }
                        }
                    }
                skip_state_slot_coalesce:;
                }

                // Compute dominance frontiers for reachable blocks.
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

                // Reusable epoch-stamped scratch buffers for per-slot pruned SSA.
                uint32_t stamp = 0;
                std::vector<uint32_t> seen_blk(nb, 0), rbw_blk(nb, 0), store_blk_st(nb, 0);
                std::vector<uint32_t> last_store_val(nb, 0);
                std::vector<uint32_t> live_in_st(nb, 0), in_idf_st(nb, 0), has_phi_st(nb, 0);
                std::vector<uint8_t> live_mask(nb, 0); // bit 0=br_t live, bit 1=br_f live, bit 2=self read (all live)
                std::vector<uint32_t> phi_idx_of(nb, 0);
                std::vector<uint32_t> in_def(nb, 0), out_def(nb, 0);
                std::vector<uint32_t> work, store_blks, phi_blks;
                constexpr uint32_t kPhiTag = 0x80000000u;
                constexpr uint32_t kUnreachTag = 0x40000000u;
                constexpr uint32_t kDeadEdgeTag = 0x20000000u;

                for (uint32_t sid : slot_order) {
                    SlotInfo& s = slots[sid];
                    if (s.bad)
                        continue;
                    if (s.n_loads == 0) {
                        for (const SlotAccess& a : s.accesses)
                            drop_ix[a.ix] = 1;
                        drop_ix[s.def_ix] = 1;
                        drop_id[sid] = 1;
                        promoted_any = true;
                        continue;
                    }
                    if (s.n_stores == 0)
                        continue;

                    stamp++;
                    work.clear();
                    store_blks.clear();
                    phi_blks.clear();

                    for (const SlotAccess& a : s.accesses) {
                        const uint32_t b = a.blk;
                        if (seen_blk[b] != stamp) {
                            seen_blk[b] = stamp;
                            if (!a.is_store) {
                                rbw_blk[b] = stamp;
                                live_in_st[b] = stamp;
                                live_mask[b] = 7u;
                                work.push_back(b);
                            }
                        }
                        if (a.is_store) {
                            if (store_blk_st[b] != stamp) {
                                store_blk_st[b] = stamp;
                                store_blks.push_back(b);
                            }
                            last_store_val[b] = a.val;
                        }
                    }

                    // Backward liveness with correlated-edge pruning: stop at stores, ignore unreachable preds, skip
                    // predecessor edges `p -> b` whose forced successor of `b` is not live, and stop at function entry
                    // (uninitialized Function variables without an initializer hold OpUndef at entry per SPIR-V §2.16).
                    bool ok = true;
                    while (!work.empty() && ok) {
                        const uint32_t b = work.back();
                        work.pop_back();
                        if (b == 0)
                            continue;
                        const uint8_t bmask = live_mask[b];
                        const bool corr_b = has_corr_pred[b] && !(bmask & 4u);
                        for (size_t pi = 0; pi < pred[b].size(); pi++) {
                            const uint32_t p = pred[b][pi];
                            if (dom.rpo_num[p] < 0)
                                continue;
                            if (corr_b) {
                                const int32_t fs = forced_succ[b][pi];
                                if ((fs == blk_br_t[b] && !(bmask & 1u)) || (fs == blk_br_f[b] && !(bmask & 2u)))
                                    continue;
                            }
                            if (store_blk_st[p] == stamp)
                                continue;
                            uint8_t add_bits = 7u;
                            if (has_corr_pred[p]) {
                                add_bits = uint8_t((int32_t(b) == blk_br_t[p] ? 1u : 0u) |
                                                   (int32_t(b) == blk_br_f[p] ? 2u : 0u));
                                if (!add_bits)
                                    add_bits = 7u;
                            }
                            if (live_in_st[p] != stamp) {
                                live_in_st[p] = stamp;
                                live_mask[p] = add_bits;
                                work.push_back(p);
                            } else if ((live_mask[p] & add_bits) != add_bits) {
                                live_mask[p] |= add_bits;
                                work.push_back(p);
                            }
                        }
                    }
                    if (!ok)
                        continue;

                    // Pruned Iterated Dominance Frontier.
                    for (uint32_t d : store_blks) {
                        in_idf_st[d] = stamp;
                        work.push_back(d);
                    }
                    while (!work.empty() && ok) {
                        const uint32_t d = work.back();
                        work.pop_back();
                        for (uint32_t f : df[d]) {
                            if (live_in_st[f] == stamp && has_phi_st[f] != stamp) {
                                if (pred[f].size() < 2 || pred[f].size() > 32760u) {
                                    ok = false;
                                    break;
                                }
                                has_phi_st[f] = stamp;
                                phi_idx_of[f] = uint32_t(phi_blks.size());
                                phi_blks.push_back(f);
                                if (in_idf_st[f] != stamp) {
                                    in_idf_st[f] = stamp;
                                    work.push_back(f);
                                }
                            }
                        }
                    }
                    if (!ok)
                        continue;

                    // Single RPO pass along dominator tree to compute reaching definitions.
                    // Entry block starts at kDeadEdgeTag (materialized as OpUndef; never collapsed across non-dom
                    // edges) so ladder-dispatched / conditionally-initialized Function slots promote cleanly to SSA.
                    for (uint32_t b : dom.order) {
                        const uint32_t cur = (b == 0)                   ? kDeadEdgeTag
                                             : (has_phi_st[b] == stamp) ? (kPhiTag | phi_idx_of[b])
                                                                        : out_def[size_t(dom.idom[b])];
                        in_def[b] = cur;
                        if (rbw_blk[b] == stamp && cur == 0) {
                            ok = false;
                            break;
                        }
                        out_def[b] = (store_blk_st[b] == stamp) ? last_store_val[b] : cur;
                    }
                    if (!ok)
                        continue;

                    // Collect Phi incoming values (OpUndef for unreachable predecessors and correlated-dead edges).
                    const size_t nphi = phi_blks.size();
                    std::vector<std::vector<uint32_t>> phi_in(nphi);
                    for (size_t pi = 0; pi < nphi && ok; pi++) {
                        const uint32_t f = phi_blks[pi];
                        const bool corr_f = has_corr_pred[f] && !(live_mask[f] & 4u);
                        phi_in[pi].reserve(pred[f].size());
                        for (size_t k = 0; k < pred[f].size(); k++) {
                            const uint32_t p = pred[f][k];
                            if (dom.rpo_num[p] < 0) {
                                phi_in[pi].push_back(kUnreachTag);
                                continue;
                            }
                            if (corr_f) {
                                const int32_t fs = forced_succ[f][k];
                                if ((fs == blk_br_t[f] && !(live_mask[f] & 1u)) ||
                                    (fs == blk_br_f[f] && !(live_mask[f] & 2u))) {
                                    phi_in[pi].push_back(kDeadEdgeTag);
                                    continue;
                                }
                            }
                            const uint32_t v = out_def[p];
                            if (!v) {
                                ok = false;
                                break;
                            }
                            phi_in[pi].push_back(v);
                        }
                    }
                    if (!ok)
                        continue;

                    // Simplify trivial OpPhis (all reachable non-self incoming values identical) before allocating IDs.
                    // A kDeadEdgeTag arm may only collapse to `same` when `same` dominates `phi_blks[pi]` (since the
                    // dead predecessor edge is still reachable in the CFG).
                    std::vector<uint32_t> phi_rep(nphi, 0);
                    auto resolve_phi_val = [&](uint32_t v) -> uint32_t {
                        int lim = 64;
                        while ((v & kPhiTag) && phi_rep[v & ~kPhiTag] && --lim > 0)
                            v = phi_rep[v & ~kPhiTag];
                        return v;
                    };
                    auto val_doms_blk = [&](uint32_t v, uint32_t target_blk) -> bool {
                        if (v & kPhiTag)
                            return dom.dominates(int32_t(phi_blks[v & ~kPhiTag]), int32_t(target_blk));
                        auto it = def_blk_fn.find(v);
                        if (it == def_blk_fn.end() || it->second < 0)
                            return true; // global constant / function parameter dominates all blocks
                        return dom.dominates(it->second, int32_t(target_blk));
                    };
                    for (bool ch = true; ch;) {
                        ch = false;
                        for (size_t pi = 0; pi < nphi; pi++) {
                            if (phi_rep[pi])
                                continue;
                            const uint32_t self_tag = kPhiTag | uint32_t(pi);
                            uint32_t same = 0;
                            bool trivial = true;
                            bool saw_dead_edge = false;
                            for (uint32_t& iv : phi_in[pi]) {
                                iv = resolve_phi_val(iv);
                                if (iv == self_tag || iv == kUnreachTag)
                                    continue;
                                if (iv == kDeadEdgeTag) {
                                    saw_dead_edge = true;
                                    continue;
                                }
                                if (!same)
                                    same = iv;
                                else if (same != iv) {
                                    trivial = false;
                                    break;
                                }
                            }
                            if (trivial && same && same != self_tag &&
                                (!saw_dead_edge || val_doms_blk(same, phi_blks[pi]))) {
                                phi_rep[pi] = same;
                                ch = true;
                            } else if (trivial && !same && saw_dead_edge) {
                                phi_rep[pi] = kDeadEdgeTag;
                                ch = true;
                            }
                        }
                    }

                    // Verify every load has a valid non-self reaching value and check word budget.
                    size_t total_phi_words = 0;
                    for (size_t pi = 0; pi < nphi; pi++) {
                        if (!phi_rep[pi])
                            total_phi_words += 3u + 2u * pred[phi_blks[pi]].size();
                    }
                    if (total_phi_words > 2u * (4u + 4u * s.n_loads + 3u * s.n_stores) + 32u)
                        continue;

                    std::vector<std::pair<uint32_t, uint32_t>> load_maps; // (load_rid, raw_val_or_phitag)
                    load_maps.reserve(s.n_loads);
                    uint32_t cur_blk_scan = ~0u;
                    uint32_t cur_val_scan = 0;
                    for (const SlotAccess& a : s.accesses) {
                        if (a.blk != cur_blk_scan) {
                            cur_blk_scan = a.blk;
                            cur_val_scan = resolve_phi_val(in_def[a.blk]);
                        }
                        if (a.is_store) {
                            cur_val_scan = a.val;
                        } else {
                            if (!cur_val_scan || cur_val_scan == a.val || cur_val_scan == kUnreachTag) {
                                ok = false;
                                break;
                            }
                            load_maps.push_back({a.val, cur_val_scan});
                        }
                    }
                    if (!ok)
                        continue;

                    // Commit: allocate real SPIR-V IDs for surviving OpPhis and emit them.
                    std::vector<uint32_t> phi_real(nphi, 0);
                    for (size_t pi = 0; pi < nphi; pi++) {
                        if (!phi_rep[pi])
                            phi_real[pi] = m.id();
                    }
                    auto materialize = [&](uint32_t v) -> uint32_t {
                        v = resolve_phi_val(v);
                        if (v == kUnreachTag || v == kDeadEdgeTag)
                            return get_undef(s.val_ty);
                        return (v & kPhiTag) ? phi_real[v & ~kPhiTag] : v;
                    };
                    for (size_t pi = 0; pi < nphi; pi++) {
                        if (phi_rep[pi])
                            continue;
                        const uint32_t f = phi_blks[pi];
                        const uint32_t pwc = uint32_t(3u + 2u * pred[f].size());
                        auto& vec = new_phis[lbl_ix[f]];
                        vec.push_back((pwc << 16) | spv::OpPhi);
                        vec.push_back(s.val_ty);
                        vec.push_back(phi_real[pi]);
                        for (size_t k = 0; k < pred[f].size(); k++) {
                            vec.push_back(materialize(phi_in[pi][k]));
                            vec.push_back(blk_lbl[pred[f][k]]);
                        }
                    }
                    for (const auto& [lrid, rv] : load_maps) {
                        alias[lrid] = materialize(rv);
                        drop_id[lrid] = 1;
                    }
                    for (const SlotAccess& a : s.accesses)
                        drop_ix[a.ix] = 1;
                    drop_ix[s.def_ix] = 1;
                    drop_id[sid] = 1;
                    promoted_any = true;
                }
            }

            for (uint32_t lbl : blk_lbl)
                blk_of_lbl[lbl] = -1;
        }

        if (promoted_any) {
            const uint32_t alias_bound = uint32_t(alias.size());
            auto resolve_alias = [&](uint32_t id) -> uint32_t {
                if (id >= alias_bound || !alias[id])
                    return id;
                uint32_t r = id;
                int lim = 256;
                while (r < alias_bound && alias[r] && --lim > 0)
                    r = alias[r];
                while (id < alias_bound && alias[id] && alias[id] != r) {
                    const uint32_t nxt = alias[id];
                    alias[id] = r;
                    id = nxt;
                }
                return r;
            };
            std::vector<uint32_t> new_code;
            new_code.reserve(m.code.size());
            for (uint32_t j = 0; j < insts.size(); j++) {
                if (drop_ix[j])
                    continue;
                const InstRec& ir = insts[j];
                const size_t dst = new_code.size();
                new_code.insert(new_code.end(), m.code.begin() + ptrdiff_t(ir.off),
                                m.code.begin() + ptrdiff_t(ir.off + ir.wc));
                for_each_id_operand(ir.op, ir.wc, [&](uint32_t k) {
                    const uint32_t id = new_code[dst + k];
                    if (id < alias_bound && alias[id])
                        new_code[dst + k] = resolve_alias(id);
                });
                if (auto pit = new_phis.find(j); pit != new_phis.end()) {
                    auto& pv = pit->second;
                    for (size_t p = 0; p < pv.size();) {
                        const uint32_t pwc = pv[p] >> 16;
                        for (uint32_t k = 3; k + 1 < pwc; k += 2) {
                            if (pv[p + k] < alias_bound && alias[pv[p + k]])
                                pv[p + k] = resolve_alias(pv[p + k]);
                        }
                        p += pwc;
                    }
                    new_code.insert(new_code.end(), pv.begin(), pv.end());
                }
            }
            m.code = std::move(new_code);
            strip_removed_meta(drop_id);
            rebuild_deco_bits();
        }
    }();
}

} // namespace xlat::ir::spv_opt
