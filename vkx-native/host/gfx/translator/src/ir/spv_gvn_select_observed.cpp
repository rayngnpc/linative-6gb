// Step 8a: Post-mem2reg backward observed-condition OpSelect elimination.
#include "spv_opt_internal.h"

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xlat::ir::spv_opt {

void gvn_eliminate_observed_selects(spv::Module& m, GvnModuleInfo& info) {
    const uint32_t glsl_ext_id = info.glsl_ext_id;
    const uint32_t bound = info.bound;
    const auto& pure_helper_fn = info.pure_helper_fn;
    const auto& int_ty_words = info.int_ty_words;
    const auto& ty_kind = info.ty_kind;
    const auto& id_type = info.id_type;
    auto& deco_bits = info.deco_bits;
    auto id_is_const = [&](uint32_t id, uint64_t& out) -> bool { return info.id_is_const(id, out); };
    auto strip_removed_meta = [&](const std::vector<uint8_t>& dropped_ids) {
        spv_opt::strip_removed_meta(m, dropped_ids);
    };
    auto rebuild_deco_bits = [&]() { info.rebuild_deco_bits(m); };

    // 8a. Post-mem2reg backward observed-condition OpSelect elimination.
    //     For every pure per-lane SSA value, compute the widest lane condition under which its value can reach any
    //     observable sink (cross-lane subgroup/quad ops, derivatives, images, branches, memory stores/loads, returns,
    //     non-pure calls). In Fragment modules, write-only StorageClass::Output stores never observe HelperInvocation
    //     lanes (Vulkan §16.7 / §26.3: helper invocations discard fragment outputs and cannot un-demote). Any
    //     undecorated OpSelect whose condition is implied true (or false) on all observed lanes collapses directly to
    //     its live arm, killing dead inactive-lane registers and exposing trivial OpPhis.
    {
        const uint32_t ob = m.bound;
        rebuild_deco_bits();

        // Check whether all OpEntryPoint entries in this module are Fragment (ExecutionModel Fragment = 4).
        bool is_fragment_mod = false;
        {
            uint32_t ep_cnt = 0;
            bool all_frag = true;
            for (size_t i = 0; i < m.entries.size();) {
                const uint32_t wc = m.entries[i] >> 16, op = m.entries[i] & 0xffff;
                if (!wc || i + wc > m.entries.size())
                    break;
                if (op == spv::OpEntryPoint && wc >= 4) {
                    ep_cnt++;
                    if (m.entries[i + 1] != 4u /*ExecutionModel::Fragment*/)
                        all_frag = false;
                }
                i += wc;
            }
            is_fragment_mod = (ep_cnt > 0 && all_frag);
        }

        // Find BuiltIn HelperInvocation variable and write-only Output variables.
        uint32_t helper_var = 0;
        for (size_t i = 0; i < m.annots.size();) {
            const uint32_t wc = m.annots[i] >> 16, op = m.annots[i] & 0xffff;
            if (!wc || i + wc > m.annots.size())
                break;
            if (op == spv::OpDecorate && wc >= 4 && m.annots[i + 2] == spv::DecBuiltIn &&
                m.annots[i + 3] == BuiltInHelperInvocation && m.annots[i + 1] < ob) {
                helper_var = m.annots[i + 1];
            }
            i += wc;
        }
        std::vector<uint32_t> ptr_root8a(ob, 0);
        std::vector<uint8_t> is_out_var8a(ob, 0);
        std::vector<uint8_t> out_var_read8a(ob, 0);
        for (size_t i = 0; i < m.globals.size();) {
            const uint32_t wc = m.globals[i] >> 16, op = m.globals[i] & 0xffff;
            if (!wc || i + wc > m.globals.size())
                break;
            if (op == spv::OpVariable && wc >= 4 && m.globals[i + 2] < ob) {
                const uint32_t vid = m.globals[i + 2], sc = m.globals[i + 3];
                ptr_root8a[vid] = vid;
                if (sc == spv::Output)
                    is_out_var8a[vid] = 1;
            }
            i += wc;
        }
        // Propagate Output pointer roots through OpAccessChain / OpInBoundsAccessChain and detect any read/escape.
        std::vector<std::pair<uint32_t, uint32_t>> ac8a;
        for (size_t i = 0; i < m.code.size();) {
            const uint32_t wc = m.code[i] >> 16, op = m.code[i] & 0xffff;
            if (!wc || i + wc > m.code.size())
                break;
            if ((op == spv::OpAccessChain || op == OpInBoundsAccessChain) && wc >= 4 && m.code[i + 2] < ob &&
                m.code[i + 3] < ob) {
                ac8a.push_back({m.code[i + 2], m.code[i + 3]});
            }
            i += wc;
        }
        for (bool ch = true; ch;) {
            ch = false;
            for (const auto& [r, base] : ac8a) {
                if (!ptr_root8a[r] && ptr_root8a[base]) {
                    ptr_root8a[r] = ptr_root8a[base];
                    ch = true;
                }
            }
        }
        for (size_t i = 0; i < m.code.size();) {
            const uint32_t wc = m.code[i] >> 16, op = m.code[i] & 0xffff;
            if (!wc || i + wc > m.code.size())
                break;
            if (op == spv::OpLoad && wc >= 4 && m.code[i + 3] < ob) {
                const uint32_t rv = ptr_root8a[m.code[i + 3]];
                if (rv && is_out_var8a[rv])
                    out_var_read8a[rv] = 1;
            } else if (op == spv::OpFunctionCall && wc >= 4) {
                for (uint32_t k = 4; k < wc; k++) {
                    const uint32_t a = m.code[i + k];
                    if (a < ob && ptr_root8a[a] && is_out_var8a[ptr_root8a[a]])
                        out_var_read8a[ptr_root8a[a]] = 1;
                }
            } else if (op != spv::OpStore && op != spv::OpAccessChain && op != OpInBoundsAccessChain) {
                for_each_id_operand(op, wc, [&](uint32_t k) {
                    const uint32_t a = m.code[i + k];
                    if (a < ob && ptr_root8a[a] && is_out_var8a[ptr_root8a[a]])
                        out_var_read8a[ptr_root8a[a]] = 1;
                });
            }
            i += wc;
        }

        auto is_explicit_img_read8a = [](uint16_t op) -> bool {
            return op == spv::OpImageSampleExplicitLod || op == spv::OpImageSampleDrefExplicitLod ||
                   op == spv::OpImageFetch || op == spv::OpImageGather || op == spv::OpImageDrefGather;
        };
        auto is_pure_per_lane8a = [&](uint16_t op, const uint32_t* w, uint32_t wc) -> bool {
            if (op == spv::OpPhi || op == spv::OpSelect || is_explicit_img_read8a(op))
                return true;
            if (op == spv::OpFunctionCall)
                return wc >= 4 && w[3] < bound && pure_helper_fn[w[3]];
            if (op == spv::OpAccessChain || op == OpInBoundsAccessChain || op == spv::OpConvertUToPtr || op == OpUDiv ||
                op == OpSDiv || op == OpUMod || op == OpSRem || op == OpSMod)
                return false;
            return is_pure_op(op, w, wc, glsl_ext_id);
        };

        const std::vector<FnSpan> fns8a = collect_spv_funcs(m.code);

        std::vector<uint32_t> sel_rep(ob, 0);
        std::vector<uint8_t> sel_drop_id(ob, 0);
        bool any_sel_elim = false;
        std::vector<int32_t> blk_of8a(ob, -1);

        constexpr int32_t kObsAny = 0x7fffffff;
        struct ObsState {
            uint8_t visited = 0;
            uint8_t no_helper = 0;
            int32_t cond = 0; // +id (true), -id (false), or kObsAny
        };

        for (const FnSpan& fn : fns8a) {
            std::vector<BlockSpan> blks;
            std::vector<uint32_t> lbls;
            for (size_t i = fn.start; i < fn.end;) {
                const uint32_t wc = m.code[i] >> 16, op = m.code[i] & 0xffff;
                if (!wc || i + wc > fn.end)
                    break;
                if (op == spv::OpLabel && wc >= 2 && m.code[i + 1] < ob) {
                    if (!blks.empty())
                        blks.back().end = i;
                    blk_of8a[m.code[i + 1]] = int32_t(blks.size());
                    lbls.push_back(m.code[i + 1]);
                    blks.push_back({i, fn.end});
                } else if (op == spv::OpFunctionEnd && !blks.empty()) {
                    blks.back().end = i;
                }
                i += wc;
            }
            const size_t nb = blks.size();
            if (!nb)
                continue;

            std::vector<std::vector<uint32_t>> succ(nb), pred(nb);
            std::vector<uint8_t> is_loop_hdr(nb, 0);
            std::vector<uint32_t> blk_br_c8a(nb, 0);
            std::vector<int32_t> blk_br_t8a(nb, -1), blk_br_f8a(nb, -1);
            for (size_t b = 0; b < nb; b++) {
                size_t last_off = blks[b].start;
                for (size_t i = blks[b].start; i < blks[b].end;) {
                    const uint32_t wc = m.code[i] >> 16, op = m.code[i] & 0xffff;
                    if (!wc || i + wc > blks[b].end)
                        break;
                    if (op == spv::OpLoopMerge)
                        is_loop_hdr[b] = 1;
                    last_off = i;
                    i += wc;
                }
                const uint32_t wc = m.code[last_off] >> 16;
                const uint16_t top = uint16_t(m.code[last_off] & 0xffff);
                if (top == spv::OpBranchConditional && wc >= 4 && m.code[last_off + 2] < ob &&
                    m.code[last_off + 3] < ob) {
                    blk_br_c8a[b] = m.code[last_off + 1];
                    blk_br_t8a[b] = blk_of8a[m.code[last_off + 2]];
                    blk_br_f8a[b] = blk_of8a[m.code[last_off + 3]];
                }
                for_each_term_target(&m.code[last_off], wc, id_type, int_ty_words, [&](uint32_t l) {
                    if (l < ob && blk_of8a[l] >= 0) {
                        const uint32_t t = uint32_t(blk_of8a[l]);
                        succ[b].push_back(t);
                        pred[t].push_back(uint32_t(b));
                    }
                });
            }
            const SpvDomTree dom = build_dom_tree(nb, succ, pred);
            auto dom_eq = [&](int32_t a, int32_t b_id) -> bool {
                if (a < 0 || b_id < 0)
                    return false;
                if (a == b_id)
                    return true;
                return dom.tin[a] >= 0 && dom.tin[b_id] >= 0 && dom.tin[a] <= dom.tin[b_id] &&
                       dom.tout[b_id] <= dom.tout[a];
            };
            auto strict_dom = [&](int32_t a, int32_t b_id) -> bool {
                return a >= 0 && b_id >= 0 && a != b_id && dom_eq(a, b_id);
            };
            for (size_t b = 0; b < nb; b++) {
                for (uint32_t p : pred[b]) {
                    if (dom_eq(int32_t(b), int32_t(p)))
                        is_loop_hdr[b] = 1;
                }
            }

            struct Inst8a {
                size_t off;
                uint32_t wc;
                uint16_t op;
                uint32_t rid;
                uint32_t blk;
            };
            std::vector<Inst8a> fn_insts;
            fn_insts.reserve((fn.end - fn.start) / 4);
            std::vector<int32_t> def_blk8a(ob, -1);
            std::vector<uint32_t> def_ix8a(ob, ~0u);
            std::vector<uint16_t> def_op8a(ob, 0);
            std::vector<uint32_t> def_a08a(ob, 0), def_a18a(ob, 0);
            uint32_t helper_id = 0;
            for (size_t b = 0; b < nb; b++) {
                for (size_t i = blks[b].start; i < blks[b].end;) {
                    const uint32_t wc = m.code[i] >> 16, op = m.code[i] & 0xffff;
                    if (!wc || i + wc > blks[b].end)
                        break;
                    const uint32_t rid = (has_result_id(op) && wc >= 3) ? m.code[i + 2] : 0u;
                    const uint32_t ix = uint32_t(fn_insts.size());
                    fn_insts.push_back({i, wc, uint16_t(op), rid, uint32_t(b)});
                    if (rid && rid < ob) {
                        def_blk8a[rid] = int32_t(b);
                        def_ix8a[rid] = ix;
                        def_op8a[rid] = uint16_t(op);
                        if (wc >= 4)
                            def_a08a[rid] = m.code[i + 3];
                        if (wc >= 5)
                            def_a18a[rid] = m.code[i + 4];
                        if (b == 0 && is_fragment_mod && helper_var && !helper_id && op == spv::OpLoad && wc >= 4 &&
                            m.code[i + 3] == helper_var) {
                            helper_id = rid;
                        }
                    }
                    i += wc;
                }
            }

            auto canon_c = [&](int32_t c) -> int32_t {
                if (c == 0 || c == kObsAny)
                    return c;
                for (int hop = 0; hop < 8; hop++) {
                    const uint32_t u = uint32_t(c > 0 ? c : -c);
                    if (u < ob && def_op8a[u] == spv::OpLogicalNot && deco_bits[u] == 0u && def_a08a[u] > 0 &&
                        def_a08a[u] < ob) {
                        c = (c > 0) ? -int32_t(def_a08a[u]) : int32_t(def_a08a[u]);
                    } else {
                        break;
                    }
                }
                return c;
            };
            // Collect implied signed boolean factors of `c` (BFS order, strongest first, max 12).
            auto collect_fac = [&](int32_t c, int32_t out[12]) -> uint32_t {
                c = canon_c(c);
                if (c == 0 || c == kObsAny)
                    return 0;
                uint32_t n = 0;
                auto push = [&](int32_t x) {
                    x = canon_c(x);
                    if (x == 0 || x == kObsAny || n >= 12)
                        return;
                    for (uint32_t k = 0; k < n; k++)
                        if (out[k] == x)
                            return;
                    out[n++] = x;
                };
                push(c);
                for (uint32_t h = 0; h < n && n < 12; h++) {
                    const int32_t cur = out[h];
                    const uint32_t u = uint32_t(cur > 0 ? cur : -cur);
                    if (u >= ob || deco_bits[u] != 0u)
                        continue;
                    if (cur > 0 && def_op8a[u] == spv::OpLogicalAnd) {
                        push(int32_t(def_a08a[u]));
                        push(int32_t(def_a18a[u]));
                    } else if (cur < 0 && def_op8a[u] == spv::OpLogicalOr) {
                        push(-int32_t(def_a08a[u]));
                        push(-int32_t(def_a18a[u]));
                    }
                }
                return n;
            };
            auto c_implies = [&](int32_t sub, int32_t sup) -> bool {
                sup = canon_c(sup);
                if (sup == 0 || sup == kObsAny)
                    return false;
                int32_t fac[12];
                const uint32_t n = collect_fac(sub, fac);
                for (uint32_t k = 0; k < n; k++)
                    if (fac[k] == sup)
                        return true;
                return false;
            };
            auto join_c = [&](int32_t a, int32_t b_c) -> int32_t {
                if (a == 0)
                    return b_c;
                if (b_c == 0)
                    return a;
                if (a == kObsAny || b_c == kObsAny)
                    return kObsAny;
                a = canon_c(a);
                b_c = canon_c(b_c);
                if (a == b_c)
                    return a;
                int32_t fa[12], fb[12];
                const uint32_t na = collect_fac(a, fa), nb_f = collect_fac(b_c, fb);
                for (uint32_t i = 0; i < na; i++) {
                    for (uint32_t j = 0; j < nb_f; j++) {
                        if (fa[i] == fb[j])
                            return fa[i];
                    }
                }
                return kObsAny;
            };
            auto narrow_c = [&](int32_t cur, int32_t extra) -> int32_t {
                extra = canon_c(extra);
                if (cur == kObsAny || cur == 0)
                    return extra;
                if (c_implies(cur, extra))
                    return cur;
                if (c_implies(extra, cur))
                    return extra;
                // When incomparable, preserve an outer positive exec condition across negated inner-branch false arms
                // (e.g. `+%outer_exec` across `!%inner_exec`), while allowing a positive condition to replace a negated
                // one, and preferring a strictly deeper loop-header OpPhi exec mask over a shallower outer condition.
                if (extra < 0 && cur > 0)
                    return cur;
                if (cur < 0 && extra > 0)
                    return extra;
                if (extra > 0 && cur > 0 && uint32_t(extra) < ob && uint32_t(cur) < ob &&
                    def_op8a[uint32_t(extra)] == spv::OpPhi) {
                    const int32_t eb = def_blk8a[uint32_t(extra)];
                    const int32_t cb = def_blk8a[uint32_t(cur)];
                    if (eb >= 0 && is_loop_hdr[size_t(eb)] && cb >= 0 && strict_dom(cb, eb))
                        return extra;
                }
                return cur;
            };

            // Detect monotone-shrinking boolean loop-header OpPhis (`cu_{i+1} => cu_i` on every backedge):
            // once a lane is inactive (`!cu`), it remains inactive on all subsequent iterations of that loop.
            std::vector<uint8_t> mono_bool_phi;
            bool has_loop_8a = false;
            bool has_shuffle_8a = false;
            for (const Inst8a& ir : fn_insts) {
                if (ir.op == 345u /*OpGroupNonUniformShuffle*/)
                    has_shuffle_8a = true;
                if (ir.op == spv::OpPhi && is_loop_hdr[ir.blk])
                    has_loop_8a = true;
            }
            if (has_loop_8a) {
                mono_bool_phi.assign(ob, 0);
                auto implies_mono = [&](auto&& self, uint32_t a, uint32_t target, uint32_t hdr_blk, int depth) -> bool {
                    if (a == target)
                        return true;
                    if (!a || a >= ob || depth > 6)
                        return false;
                    if (deco_bits[a] != 0u)
                        return false;
                    if (def_op8a[a] == spv::OpLogicalAnd)
                        return self(self, def_a08a[a], target, hdr_blk, depth + 1) ||
                               self(self, def_a18a[a], target, hdr_blk, depth + 1);
                    if (def_op8a[a] == spv::OpSelect && def_ix8a[a] != ~0u) {
                        const Inst8a& sir = fn_insts[def_ix8a[a]];
                        if (sir.wc == 6) {
                            const uint32_t* sw = &m.code[sir.off];
                            uint64_t fv = 0;
                            if (sw[3] == target && id_is_const(sw[5], fv) && fv == 0)
                                return true;
                            return self(self, sw[4], target, hdr_blk, depth + 1) &&
                                   self(self, sw[5], target, hdr_blk, depth + 1);
                        }
                    }
                    if (def_op8a[a] == spv::OpPhi && def_ix8a[a] != ~0u) {
                        const Inst8a& pir = fn_insts[def_ix8a[a]];
                        if (pir.blk == hdr_blk || is_loop_hdr[pir.blk])
                            return false;
                        const uint32_t* pw = &m.code[pir.off];
                        bool has_arm = false;
                        for (uint32_t k = 3; k + 1 < pir.wc; k += 2) {
                            if (pw[k] == a)
                                continue;
                            has_arm = true;
                            if (!self(self, pw[k], target, hdr_blk, depth + 1))
                                return false;
                        }
                        return has_arm;
                    }
                    return false;
                };
                for (const Inst8a& ir : fn_insts) {
                    if (ir.op != spv::OpPhi || !ir.rid || ir.rid >= ob || !is_loop_hdr[ir.blk] ||
                        deco_bits[ir.rid] != 0u)
                        continue;
                    const uint32_t rty = m.code[ir.off + 1];
                    if (rty >= bound || ty_kind[rty] != TK_Bool)
                        continue;
                    const uint32_t* w = &m.code[ir.off];
                    bool has_back = false, all_back_ok = true;
                    for (uint32_t k = 3; k + 1 < ir.wc; k += 2) {
                        const uint32_t pl = w[k + 1];
                        const int32_t pb = (pl < ob) ? blk_of8a[pl] : -1;
                        if (pb >= 0 && dom_eq(int32_t(ir.blk), pb)) {
                            has_back = true;
                            if (!implies_mono(implies_mono, w[k], ir.rid, ir.blk, 0)) {
                                all_back_ok = false;
                                break;
                            }
                        }
                    }
                    if (has_back && all_back_ok)
                        mono_bool_phi[ir.rid] = 1;
                }
            }

            // Collect dominating single-pred branch facts per block for guarded FindILsb(mask) shuffles.
            std::vector<std::vector<int32_t>> kt8a;
            if (has_shuffle_8a) {
                kt8a.resize(nb);
                for (uint32_t b : dom.order) {
                    if (b == 0)
                        continue;
                    const int32_t idm = dom.idom[b];
                    if (idm >= 0 && uint32_t(idm) != b)
                        kt8a[b] = kt8a[size_t(idm)];
                    if (pred[b].size() == 1) {
                        const uint32_t p = pred[b][0];
                        if (blk_br_c8a[p] && blk_br_t8a[p] != blk_br_f8a[p]) {
                            if (int32_t(b) == blk_br_t8a[p])
                                kt8a[b].push_back(canon_c(int32_t(blk_br_c8a[p])));
                            else if (int32_t(b) == blk_br_f8a[p])
                                kt8a[b].push_back(canon_c(-int32_t(blk_br_c8a[p])));
                        }
                    }
                }
            }
            auto mask_to_ballot_pred = [&](auto&& self, uint32_t m_id, int d) -> uint32_t {
                if (!m_id || m_id >= ob || d > 6 || def_ix8a[m_id] == ~0u)
                    return 0u;
                const Inst8a& mir = fn_insts[def_ix8a[m_id]];
                const uint32_t* mw = &m.code[mir.off];
                if (mir.op == OpGroupNonUniformBroadcastFirst && mir.wc == 5)
                    return self(self, mw[4], d + 1);
                if (mir.op == spv::OpCompositeExtract && mir.wc == 5 && mw[4] == 0 && mw[3] < ob &&
                    def_ix8a[mw[3]] != ~0u) {
                    const Inst8a& bir = fn_insts[def_ix8a[mw[3]]];
                    if (bir.op == OpGroupNonUniformBallot && bir.wc == 5)
                        return m.code[bir.off + 4];
                }
                if (mir.op == spv::OpBitwiseAnd && mir.wc == 5) {
                    if (const uint32_t p0 = self(self, mw[3], d + 1))
                        return p0;
                    return self(self, mw[4], d + 1);
                }
                return 0u;
            };
            auto mask_known_nz8a = [&](uint32_t b, uint32_t m_id, uint32_t mp) -> bool {
                for (int32_t fc : kt8a[b]) {
                    const uint32_t u = uint32_t(fc > 0 ? fc : -fc);
                    if (u >= ob || def_ix8a[u] == ~0u)
                        continue;
                    const Inst8a& cir = fn_insts[def_ix8a[u]];
                    const uint32_t* cw = &m.code[cir.off];
                    uint64_t kv = 0;
                    if (fc > 0 && cir.op == spv::OpINotEqual && cir.wc == 5 &&
                        ((cw[3] == m_id && id_is_const(cw[4], kv) && kv == 0) ||
                         (cw[4] == m_id && id_is_const(cw[3], kv) && kv == 0)))
                        return true;
                    if (fc < 0 && cir.op == spv::OpIEqual && cir.wc == 5 &&
                        ((cw[3] == m_id && id_is_const(cw[4], kv) && kv == 0) ||
                         (cw[4] == m_id && id_is_const(cw[3], kv) && kv == 0)))
                        return true;
                    if (fc > 0 && cir.op == OpGroupNonUniformAny && cir.wc == 5 && mp &&
                        c_implies(int32_t(cw[4]), int32_t(mp)))
                        return true;
                }
                return false;
            };

            std::vector<ObsState> obs(ob);
            std::vector<uint32_t> work8a;
            std::vector<uint8_t> in_work(fn_insts.size(), 0);
            work8a.reserve(fn_insts.size());

            auto project_cond_for = [&](int32_t cond, uint32_t target_id) -> int32_t {
                if (cond == 0 || cond == kObsAny)
                    return cond;
                const int32_t vb = def_blk8a[target_id];
                auto dom_ok = [&](int32_t c) -> bool {
                    const uint32_t cu = uint32_t(c > 0 ? c : -c);
                    const int32_t cb = cu < ob ? def_blk8a[cu] : -1;
                    if (cb < 0)
                        return true;
                    const bool same_blk_phis =
                        (cb == vb && def_op8a[cu] == spv::OpPhi && def_op8a[target_id] == spv::OpPhi);
                    return (cb != vb) ? dom_eq(cb, vb) : (same_blk_phis || def_ix8a[cu] < def_ix8a[target_id]);
                };
                if (dom_ok(cond))
                    return cond;
                int32_t fac[12];
                const uint32_t nf = collect_fac(cond, fac);
                for (uint32_t k = 0; k < nf; k++) {
                    if (dom_ok(fac[k]))
                        return fac[k];
                }
                return kObsAny;
            };

            auto push_obs = [&](uint32_t id, ObsState st) {
                if (!id || id >= ob || def_ix8a[id] == ~0u)
                    return;
                // Ensure any carried SSA condition dominates `id`'s defining block (and precedes it in same block;
                // OpPhis in the same block execute simultaneously on block entry), projecting inner LAnd factors to
                // their strongest dominating factor instead of widening immediately to kObsAny.
                if (st.cond != 0 && st.cond != kObsAny)
                    st.cond = project_cond_for(st.cond, id);
                ObsState& dst = obs[id];
                ObsState merged;
                if (!dst.visited) {
                    merged = st;
                } else {
                    merged.visited = 1;
                    merged.cond = join_c(dst.cond, st.cond);
                    merged.no_helper = uint8_t(dst.no_helper & st.no_helper);
                }
                if (merged.visited != dst.visited || merged.cond != dst.cond || merged.no_helper != dst.no_helper) {
                    dst = merged;
                    const uint32_t dix = def_ix8a[id];
                    if (dix != ~0u && !in_work[dix]) {
                        in_work[dix] = 1;
                        work8a.push_back(dix);
                    }
                }
            };

            const ObsState kAnyState{1, 0, kObsAny};
            // Seed all root (non-pure-per-lane) instructions.
            for (uint32_t ix = 0; ix < fn_insts.size(); ix++) {
                const Inst8a& ir = fn_insts[ix];
                const uint32_t* w = &m.code[ir.off];
                if (ir.op == spv::OpLabel || ir.op == spv::OpSelectionMerge || ir.op == spv::OpLoopMerge ||
                    ir.op == spv::OpBranch || ir.op == spv::OpReturn || ir.op == spv::OpUnreachable ||
                    ir.op == spv::OpVariable)
                    continue;
                if (ir.rid && ir.rid < ob && deco_bits[ir.rid] <= 1u && is_pure_per_lane8a(ir.op, w, ir.wc)) {
                    // Explicit-LOD/Fetch/Gather image ops are per-lane on their coordinate/LOD/dref operands, but
                    // keep the descriptor/sampled-image operand w[3] conservatively observed on all lanes so
                    // NonUniform descriptor indexing is never altered on inactive lanes.
                    if (is_explicit_img_read8a(ir.op) && ir.wc > 3)
                        push_obs(w[3], kAnyState);
                    continue;
                }
                // Guarded ReadFirstLane lowered as OpGroupNonUniformShuffle(Subgroup, val, FindILsb(mask) & 31):
                // when `mask` is proven nonzero in this block and its bits imply `mp`, only lanes with `mp == true`
                // can ever be read from `val`.
                if (ir.op == 345u /*OpGroupNonUniformShuffle*/ && ir.wc == 6 && glsl_ext_id != 0) {
                    uint32_t fid = w[5];
                    if (fid < ob && def_ix8a[fid] != ~0u && def_op8a[fid] == spv::OpBitwiseAnd) {
                        const uint32_t* aw = &m.code[fn_insts[def_ix8a[fid]].off];
                        uint64_t kv = 0;
                        if (id_is_const(aw[4], kv) && kv == 31u)
                            fid = aw[3];
                        else if (id_is_const(aw[3], kv) && kv == 31u)
                            fid = aw[4];
                    }
                    if (fid < ob && def_ix8a[fid] != ~0u) {
                        const Inst8a& fir = fn_insts[def_ix8a[fid]];
                        const uint32_t* fw = &m.code[fir.off];
                        if (fir.op == spv::OpExtInst && fir.wc == 6 && fw[3] == glsl_ext_id &&
                            fw[4] == 73u /*FindILsb*/) {
                            const uint32_t mask_id = fw[5];
                            const uint32_t mp = mask_to_ballot_pred(mask_to_ballot_pred, mask_id, 0);
                            if (mp && mask_known_nz8a(ir.blk, mask_id, mp)) {
                                push_obs(w[3], kAnyState);
                                push_obs(w[4], ObsState{1, 0, int32_t(mp)});
                                push_obs(w[5], kAnyState);
                                continue;
                            }
                        }
                    }
                }
                if (ir.op == spv::OpStore && ir.wc >= 3 && helper_id && w[1] < ob && ptr_root8a[w[1]] &&
                    is_out_var8a[ptr_root8a[w[1]]] && !out_var_read8a[ptr_root8a[w[1]]]) {
                    push_obs(w[1], kAnyState);
                    push_obs(w[2], ObsState{1, 1, -int32_t(helper_id)});
                    continue;
                }
                for_each_id_operand(ir.op, ir.wc, [&](uint32_t k) { push_obs(w[k], kAnyState); });
            }

            // Backward monotone fixed-point propagation.
            while (!work8a.empty()) {
                const uint32_t ix = work8a.back();
                work8a.pop_back();
                in_work[ix] = 0;
                const Inst8a& ir = fn_insts[ix];
                if (!ir.rid || ir.rid >= ob || !obs[ir.rid].visited)
                    continue;
                const ObsState st = obs[ir.rid];
                const uint32_t* w = &m.code[ir.off];

                if (ir.op == spv::OpSelect && ir.wc == 6) {
                    const uint32_t sc = w[3], sv_t = w[4], sv_f = w[5];
                    // Optimistic dead-arm pruning: if all currently-observed lanes already imply `sc == true`
                    // (`dead_f`), do not propagate liveness into the unreachable false arm `sv_f` (breaking dead
                    // loop-carried inactive-lane self-preservation cycles). Monotonicity is preserved: if `obs[rid]`
                    // later widens so `dead_f` becomes false, this instruction is re-processed and pushes `sv_f`.
                    const bool dead_f = (st.no_helper && helper_id && c_implies(-int32_t(helper_id), int32_t(sc))) ||
                                        (st.cond != 0 && st.cond != kObsAny && c_implies(st.cond, int32_t(sc)));
                    const bool dead_t =
                        !dead_f && ((st.no_helper && helper_id && c_implies(-int32_t(helper_id), -int32_t(sc))) ||
                                    (st.cond != 0 && st.cond != kObsAny && c_implies(st.cond, -int32_t(sc))));
                    if (dead_f) {
                        push_obs(sv_t, st);
                    } else if (dead_t) {
                        push_obs(sv_f, st);
                    } else {
                        push_obs(sc, st);
                        ObsState st_t = st;
                        st_t.cond = narrow_c(st.cond, int32_t(sc));
                        if (helper_id && !st_t.no_helper && c_implies(int32_t(sc), -int32_t(helper_id)))
                            st_t.no_helper = 1;
                        push_obs(sv_t, st_t);
                        ObsState st_f = st;
                        st_f.cond = narrow_c(st.cond, -int32_t(sc));
                        if (helper_id && !st_f.no_helper && c_implies(-int32_t(sc), -int32_t(helper_id)))
                            st_f.no_helper = 1;
                        push_obs(sv_f, st_f);
                    }
                } else if ((ir.op == spv::OpLogicalAnd || ir.op == spv::OpLogicalOr) && ir.wc == 5) {
                    // For LogicalAnd(a, b), `b` is unobserved whenever `a == false` (and for LogicalOr(a, b), `b` is
                    // unobserved whenever `a == true`). Narrow strictly in topological order (never mutually) so
                    // self-referential/symmetric simplifications like `c && c -> true` are impossible.
                    const uint32_t a = w[3], b_op = w[4];
                    const int32_t sign = (ir.op == spv::OpLogicalAnd) ? 1 : -1;
                    auto dominates_arg = [&](uint32_t x, uint32_t y) -> bool {
                        if (x == y || x >= ob || y >= ob)
                            return false;
                        const int32_t xb = def_blk8a[x], yb = def_blk8a[y];
                        if (xb < 0 || yb < 0)
                            return false;
                        return (xb != yb) ? dom_eq(xb, yb) : (def_ix8a[x] < def_ix8a[y]);
                    };
                    if (dominates_arg(a, b_op)) {
                        push_obs(a, st);
                        ObsState stb = st;
                        stb.cond = narrow_c(st.cond, sign * int32_t(a));
                        if (helper_id && !stb.no_helper && c_implies(sign * int32_t(a), -int32_t(helper_id)))
                            stb.no_helper = 1;
                        push_obs(b_op, stb);
                    } else if (dominates_arg(b_op, a)) {
                        push_obs(b_op, st);
                        ObsState sta = st;
                        sta.cond = narrow_c(st.cond, sign * int32_t(b_op));
                        if (helper_id && !sta.no_helper && c_implies(sign * int32_t(b_op), -int32_t(helper_id)))
                            sta.no_helper = 1;
                        push_obs(a, sta);
                    } else {
                        push_obs(a, st);
                        push_obs(b_op, st);
                    }
                } else if (ir.op == spv::OpPhi) {
                    // Project carried condition onto the strongest factor that is either loop-invariant (strictly
                    // dominating loop header `ir.blk`) or a positive monotone-shrinking bool OpPhi at `ir.blk`
                    // (for back-edge arms, where `cu_{i+1} => cu_i`).
                    int32_t inv_cond = kObsAny;
                    int32_t mono_cond = kObsAny;
                    if (st.cond == 0 || st.cond == kObsAny) {
                        inv_cond = st.cond;
                    } else {
                        int32_t fac[12];
                        const uint32_t nf = collect_fac(st.cond, fac);
                        for (uint32_t k = 0; k < nf; k++) {
                            const int32_t fc = fac[k];
                            const uint32_t cu = uint32_t(fc > 0 ? fc : -fc);
                            const int32_t cb = cu < ob ? def_blk8a[cu] : -1;
                            const bool inv_ok = (cb < 0) || (is_loop_hdr[ir.blk] ? strict_dom(cb, int32_t(ir.blk))
                                                                                 : dom_eq(cb, int32_t(ir.blk)));
                            if (inv_ok) {
                                inv_cond = fc;
                                break;
                            }
                            if (mono_cond == kObsAny && is_loop_hdr[ir.blk] && fc > 0 && cu < ob &&
                                !mono_bool_phi.empty() && mono_bool_phi[cu] && cb == int32_t(ir.blk)) {
                                mono_cond = fc;
                            }
                        }
                    }
                    for (uint32_t k = 3; k + 1 < ir.wc; k += 2) {
                        ObsState pst = st;
                        const uint32_t pl = w[k + 1];
                        const int32_t pb = (pl < ob) ? blk_of8a[pl] : -1;
                        if (mono_cond != kObsAny && pb >= 0 && dom_eq(int32_t(ir.blk), pb))
                            pst.cond = mono_cond;
                        else
                            pst.cond = inv_cond;
                        push_obs(w[k], pst);
                    }
                } else if (is_explicit_img_read8a(ir.op)) {
                    // Descriptor w[3] is already seeded with kAnyState; propagate `st` only to per-lane coord/dref/LOD
                    // operands (k >= 4), which have no cross-lane derivatives and never trap in hardware.
                    for_each_id_operand(ir.op, ir.wc, [&](uint32_t k) {
                        if (k >= 4)
                            push_obs(w[k], st);
                    });
                } else if (ir.op == spv::OpFunctionCall) {
                    for (uint32_t k = 4; k < ir.wc; k++)
                        push_obs(w[k], st);
                } else {
                    for_each_id_operand(ir.op, ir.wc, [&](uint32_t k) { push_obs(w[k], st); });
                }
            }

            // Simplify every undecorated OpSelect whose condition is implied true or false on all observed lanes.
            for (const Inst8a& ir : fn_insts) {
                if (ir.op != spv::OpSelect || ir.wc != 6 || !ir.rid || ir.rid >= ob || deco_bits[ir.rid] != 0u)
                    continue;
                const ObsState& st = obs[ir.rid];
                if (!st.visited)
                    continue;
                const uint32_t sc = m.code[ir.off + 3], sv_t = m.code[ir.off + 4], sv_f = m.code[ir.off + 5];
                const bool force_t = (sv_t == sv_f) ||
                                     (st.no_helper && helper_id && c_implies(-int32_t(helper_id), int32_t(sc))) ||
                                     (st.cond != 0 && st.cond != kObsAny && c_implies(st.cond, int32_t(sc)));
                const bool force_f =
                    !force_t && ((st.no_helper && helper_id && c_implies(-int32_t(helper_id), -int32_t(sc))) ||
                                 (st.cond != 0 && st.cond != kObsAny && c_implies(st.cond, -int32_t(sc))));
                if (force_t) {
                    sel_rep[ir.rid] = sv_t;
                    sel_drop_id[ir.rid] = 1;
                    any_sel_elim = true;
                } else if (force_f) {
                    sel_rep[ir.rid] = sv_f;
                    sel_drop_id[ir.rid] = 1;
                    any_sel_elim = true;
                }
            }

            for (uint32_t l : lbls)
                blk_of8a[l] = -1;
        }

        if (any_sel_elim) {
            auto resolve_s = [&](uint32_t id) -> uint32_t {
                uint32_t r = id;
                for (int hop = 0; hop < 32 && r < ob && sel_rep[r]; hop++)
                    r = sel_rep[r];
                return r;
            };
            std::vector<uint32_t> new_code;
            new_code.reserve(m.code.size());
            for (size_t i = 0; i < m.code.size();) {
                const uint32_t wc = m.code[i] >> 16, op = m.code[i] & 0xffff;
                if (!wc || i + wc > m.code.size())
                    break;
                const uint32_t rid = (has_result_id(op) && wc >= 3) ? m.code[i + 2] : 0u;
                if (!(rid && rid < ob && sel_drop_id[rid])) {
                    const size_t dst = new_code.size();
                    new_code.insert(new_code.end(), m.code.begin() + ptrdiff_t(i), m.code.begin() + ptrdiff_t(i + wc));
                    for_each_id_operand(op, wc, [&](uint32_t k) {
                        const uint32_t id = new_code[dst + k];
                        if (id < ob && sel_rep[id])
                            new_code[dst + k] = resolve_s(id);
                    });
                }
                i += wc;
            }
            m.code = std::move(new_code);
            strip_removed_meta(sel_drop_id);
            rebuild_deco_bits();

            // Collapse any trivial OpPhis exposed by dead-lane OpSelect elimination, guarding dominance per function
            // so unreachable/degenerate blocks never violate SSA dominance.
            for (int r8a = 0; r8a < 4; r8a++) {
                std::vector<uint32_t> phi_rep(ob, 0);
                std::vector<uint8_t> phi_drop(ob, 0);
                bool any_p = false;
                size_t fn_s = 0;
                bool in_f = false;
                for (size_t i = 0; i < m.code.size();) {
                    const uint32_t wc = m.code[i] >> 16, op = m.code[i] & 0xffff;
                    if (!wc || i + wc > m.code.size())
                        break;
                    if (op == spv::OpFunction) {
                        fn_s = i;
                        in_f = true;
                    } else if (op == spv::OpFunctionEnd && in_f) {
                        const size_t fn_e = i + wc;
                        in_f = false;
                        std::vector<BlockSpan> blks_p;
                        std::vector<uint32_t> lbls_p;
                        for (size_t j = fn_s; j < fn_e;) {
                            const uint32_t jwc = m.code[j] >> 16, jop = m.code[j] & 0xffff;
                            if (!jwc || j + jwc > fn_e)
                                break;
                            if (jop == spv::OpLabel && jwc >= 2 && m.code[j + 1] < ob) {
                                if (!blks_p.empty())
                                    blks_p.back().end = j;
                                blk_of8a[m.code[j + 1]] = int32_t(blks_p.size());
                                lbls_p.push_back(m.code[j + 1]);
                                blks_p.push_back({j, fn_e});
                            } else if (jop == spv::OpFunctionEnd && !blks_p.empty()) {
                                blks_p.back().end = j;
                            }
                            j += jwc;
                        }
                        const size_t nbp = blks_p.size();
                        if (nbp > 0) {
                            std::vector<std::vector<uint32_t>> sp(nbp), pp(nbp);
                            std::vector<int32_t> db_p(ob, -1);
                            for (size_t b = 0; b < nbp; b++) {
                                size_t lo = blks_p[b].start;
                                for (size_t j = blks_p[b].start; j < blks_p[b].end;) {
                                    const uint32_t jwc = m.code[j] >> 16, jop = m.code[j] & 0xffff;
                                    if (!jwc || j + jwc > blks_p[b].end)
                                        break;
                                    if (has_result_id(jop) && jwc >= 3 && m.code[j + 2] < ob)
                                        db_p[m.code[j + 2]] = int32_t(b);
                                    lo = j;
                                    j += jwc;
                                }
                                const uint32_t twc = m.code[lo] >> 16;
                                for_each_term_target(&m.code[lo], twc, id_type, int_ty_words, [&](uint32_t l) {
                                    if (l < ob && blk_of8a[l] >= 0) {
                                        const uint32_t t = uint32_t(blk_of8a[l]);
                                        sp[b].push_back(t);
                                        pp[t].push_back(uint32_t(b));
                                    }
                                });
                            }
                            const SpvDomTree dp = build_dom_tree(nbp, sp, pp);
                            for (size_t b = 0; b < nbp; b++) {
                                if (dp.rpo_num[b] < 0)
                                    continue;
                                for (size_t j = blks_p[b].start; j < blks_p[b].end;) {
                                    const uint32_t jwc = m.code[j] >> 16, jop = m.code[j] & 0xffff;
                                    if (!jwc || j + jwc > blks_p[b].end)
                                        break;
                                    if (jop == spv::OpPhi && jwc >= 5 && m.code[j + 2] < ob &&
                                        deco_bits[m.code[j + 2]] == 0u) {
                                        const uint32_t pid = m.code[j + 2];
                                        uint32_t uniq = 0;
                                        bool triv = true;
                                        for (uint32_t k = 3; k + 1 < jwc; k += 2) {
                                            const uint32_t v = m.code[j + k];
                                            if (v == pid)
                                                continue;
                                            if (!uniq)
                                                uniq = v;
                                            else if (uniq != v) {
                                                triv = false;
                                                break;
                                            }
                                        }
                                        if (triv && uniq) {
                                            const int32_t udb = uniq < ob ? db_p[uniq] : -1;
                                            const bool dom_ok =
                                                (udb < 0) || (udb != int32_t(b) && dp.tin[udb] >= 0 &&
                                                              dp.tin[udb] <= dp.tin[b] && dp.tout[b] <= dp.tout[udb]);
                                            if (dom_ok) {
                                                phi_rep[pid] = uniq;
                                                phi_drop[pid] = 1;
                                                any_p = true;
                                            }
                                        }
                                    }
                                    j += jwc;
                                }
                            }
                            for (uint32_t l : lbls_p)
                                blk_of8a[l] = -1;
                        }
                    }
                    i += wc;
                }
                if (!any_p)
                    break;
                auto res_p = [&](uint32_t id) -> uint32_t {
                    uint32_t r = id;
                    for (int hop = 0; hop < 32 && r < ob && phi_rep[r]; hop++)
                        r = phi_rep[r];
                    return r;
                };
                std::vector<uint32_t> nc;
                nc.reserve(m.code.size());
                for (size_t i = 0; i < m.code.size();) {
                    const uint32_t wc = m.code[i] >> 16, op = m.code[i] & 0xffff;
                    if (!wc || i + wc > m.code.size())
                        break;
                    const uint32_t rid = (has_result_id(op) && wc >= 3) ? m.code[i + 2] : 0u;
                    if (!(rid && rid < ob && phi_drop[rid])) {
                        const size_t dst = nc.size();
                        nc.insert(nc.end(), m.code.begin() + ptrdiff_t(i), m.code.begin() + ptrdiff_t(i + wc));
                        for_each_id_operand(op, wc, [&](uint32_t k) {
                            const uint32_t id = nc[dst + k];
                            if (id < ob && phi_rep[id])
                                nc[dst + k] = res_p(id);
                        });
                    }
                    i += wc;
                }
                m.code = std::move(nc);
                strip_removed_meta(phi_drop);
                rebuild_deco_bits();
            }
        }
    }
}

} // namespace xlat::ir::spv_opt
