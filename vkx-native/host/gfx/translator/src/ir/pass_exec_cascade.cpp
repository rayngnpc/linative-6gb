// Pure constant-valued EXEC narrowing cascade collapse (Step 3a2 of pass_exec_rbw).
#include "pass_exec_rbw_internal.h"

#include <algorithm>
#include <iterator>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xlat::ir::exec_rbw_detail {

// ===================================================================================================================
// Exact pure constant-valued EXEC narrowing cascade recognizer & branchless lookup collapse.
//
// Recognizes single-entry, single-join pure EXEC narrowing chains:
//   bb_0 -> bb_1 -> ... -> bb_{n-1} -> bb_n -> J   (n >= 3, every bb_i skips on MaskAny(M_{i+1}) == 0 to J)
// with zero external edges into {bb_1..bb_n}, invariant U32 selector `x`, strictly pure interior, and zero escaping
// interior values (including SGPR masks, VCC, SCC, shell_returns, regions, and outlined returns).
//
// Exact symbolic domain over all 2^32 values of `x` and `E_1 in {false, true}`:
//   - KeySet: either finite set `S` (negated=false) or cofinite set `U \ S` (negated=true). Closed under
//   NOT/AND/OR/XOR.
//   - B1Expr: pair of KeySets `(on_true, on_false)` for `E_1 == true` and `E_1 == false`.
//   - ValMap: `(def_val, sorted [(key, val)])` — exact piecewise-constant map over all 2^32 keys.
//   - ValExpr: pair of ValMaps `(on_true, on_false)` for `E_1 == true` and `E_1 == false`.
//
// Soundness theorem:
//   A join Phi `pid` at `J` with incoming values `(v_0, bb_0), ..., (v_n, bb_n)` equals `v_n(E_1, x)` on EVERY lane in
//   EVERY wave execution iff:
//     (1) `v_n.on_false` is identically `v_0` (preserves `old_v` on `!E_1`), and
//     (2) for every early exit `m in 0..n-1` and every `(E_1, x)` where `R_{m+1}(E_1, x) == false`,
//         `v_m(E_1, x) === v_n(E_1, x)`.
//   Every other live Phi at `J` must be invariant across `{bb_0..bb_n}` (`v_0 == v_1 == ... == v_n`).
//   On match, emits a pure branchless lookup in `bb_0`, replaces `(v_0, bb_0)` in `pid`, and turns `bb_0`'s
//   `CondBranch` into a constant branch directly to `J` (so `verify_ir` holds immediately and `prune_const_branches`
//   eliminates `bb_1..bb_n` and collapses `J`'s Phis).
// ===================================================================================================================

constexpr size_t kMaxCascadeKeys = 128;

struct KeySet {
    bool negated = false;
    std::vector<uint32_t> keys; // sorted, unique

    bool contains(uint32_t k) const {
        const bool in = std::binary_search(keys.begin(), keys.end(), k);
        return negated ? !in : in;
    }
    static KeySet empty() { return {false, {}}; }
    static KeySet all() { return {true, {}}; }
    static KeySet single(uint32_t k) { return {false, {k}}; }
    static KeySet except(uint32_t k) { return {true, {k}}; }
};

KeySet ks_not(const KeySet& a) {
    return {!a.negated, a.keys};
}

bool ks_binop(const KeySet& a, const KeySet& b, int op_kind, KeySet& out) {
    // op_kind: 0=AND, 1=OR, 2=XOR
    auto eval = [&](bool x, bool y) -> bool {
        if (op_kind == 0)
            return x && y;
        if (op_kind == 1)
            return x || y;
        return x != y;
    };
    const bool def_res = eval(a.negated, b.negated);
    out.negated = def_res;
    out.keys.clear();
    std::vector<uint32_t> u;
    u.reserve(a.keys.size() + b.keys.size());
    std::merge(a.keys.begin(), a.keys.end(), b.keys.begin(), b.keys.end(), std::back_inserter(u));
    u.erase(std::unique(u.begin(), u.end()), u.end());
    for (uint32_t k : u) {
        const bool r = eval(a.contains(k), b.contains(k));
        if (r != def_res)
            out.keys.push_back(k);
    }
    return out.keys.size() <= kMaxCascadeKeys;
}

struct B1Expr {
    KeySet on_t;
    KeySet on_f;
};

struct ValMap {
    ValueId def_val = 0;
    std::vector<std::pair<uint32_t, ValueId>> cases; // sorted by key; every entry has val != def_val

    ValueId at(uint32_t k) const {
        auto it = std::lower_bound(cases.begin(), cases.end(), k,
                                   [](const std::pair<uint32_t, ValueId>& p, uint32_t key) { return p.first < key; });
        if (it != cases.end() && it->first == k)
            return it->second;
        return def_val;
    }
};

struct ValExpr {
    Ty ty = Ty::Void;
    ValMap on_t;
    ValMap on_f;
};

bool vm_select(const KeySet& cond, const ValMap& tv, const ValMap& fv, ValMap& out) {
    const ValueId new_def = cond.negated ? tv.def_val : fv.def_val;
    out.def_val = new_def;
    out.cases.clear();
    std::vector<uint32_t> u;
    u.reserve(cond.keys.size() + tv.cases.size() + fv.cases.size());
    for (uint32_t k : cond.keys)
        u.push_back(k);
    for (const auto& [k, v] : tv.cases)
        u.push_back(k);
    for (const auto& [k, v] : fv.cases)
        u.push_back(k);
    std::sort(u.begin(), u.end());
    u.erase(std::unique(u.begin(), u.end()), u.end());
    for (uint32_t k : u) {
        const ValueId val = cond.contains(k) ? tv.at(k) : fv.at(k);
        if (val != new_def)
            out.cases.push_back({k, val});
    }
    return out.cases.size() <= kMaxCascadeKeys;
}

bool vm_agrees_when_false(const KeySet& R, const ValMap& a, const ValMap& b) {
    // Check: for all x in [0, 2^32-1], !R.contains(x) ==> a.at(x) == b.at(x).
    // For x outside U = R.keys U dom(a) U dom(b), !R.contains(x) == !R.negated.
    if (!R.negated && a.def_val != b.def_val)
        return false;
    std::vector<uint32_t> u;
    u.reserve(R.keys.size() + a.cases.size() + b.cases.size());
    for (uint32_t k : R.keys)
        u.push_back(k);
    for (const auto& [k, v] : a.cases)
        u.push_back(k);
    for (const auto& [k, v] : b.cases)
        u.push_back(k);
    std::sort(u.begin(), u.end());
    u.erase(std::unique(u.begin(), u.end()), u.end());
    for (uint32_t k : u) {
        if (!R.contains(k) && a.at(k) != b.at(k))
            return false;
    }
    return true;
}

bool match_maskany_cbr(const IrModule& m, BlockId b, ValueId& out_mask, ValueId& out_ma, ValueId& out_lnot,
                       BlockId& out_active, BlockId& out_skip, bool& out_taken_is_skip) {
    if (b >= m.blocks.size() || m.blocks[b].dead || !m.blocks[b].term)
        return false;
    const IrInst& tm = m.insts[m.blocks[b].term];
    if (tm.op != Op::CondBranch || !tm.args[0])
        return false;
    const BlockId taken = cbranch_taken(tm.imm);
    const BlockId fall = cbranch_fall(tm.imm);
    if (taken == fall || taken >= m.blocks.size() || fall >= m.blocks.size())
        return false;
    ValueId c = strip_copy(m, tm.args[0]);
    ValueId lnot_id = 0;
    bool inv = false;
    if (c && m.insts[c].op == Op::LNot && m.insts[c].args[0]) {
        lnot_id = c;
        inv = true;
        c = strip_copy(m, m.insts[c].args[0]);
    }
    if (!c || m.insts[c].op != Op::MaskAny || !m.insts[c].args[0])
        return false;
    bool all = false;
    if (m.is_const_mask(m.insts[c].args[0], all))
        return false;
    out_mask = strip_copy(m, m.insts[c].args[0]);
    out_ma = c;
    out_lnot = lnot_id;
    out_active = inv ? fall : taken;
    out_skip = inv ? taken : fall;
    out_taken_is_skip = inv;
    return out_active != out_skip;
}

ValueId emit_cascade_lookup(IrModule& m, BlockId ins_blk, uint32_t orig_pc, ValueId sel_x, ValueId entry_b1,
                            ValueId old_v, Ty dst_ty, const ValMap& vm) {
    auto emit_bin = [&](Op op, Ty ty, ValueId a, ValueId b, uint8_t sub = 0) -> ValueId {
        IrInst ins;
        ins.op = op;
        ins.ty = ty;
        ins.sub = sub;
        ins.args[0] = a;
        ins.args[1] = b;
        ins.orig_pc = orig_pc;
        return m.add(ins_blk, ins);
    };
    auto emit_sel = [&](ValueId cond, ValueId tv, ValueId fv) -> ValueId {
        if (tv == fv)
            return tv;
        bool cb = false;
        if (m.is_const_bool(cond, cb))
            return cb ? tv : fv;
        IrInst ins;
        ins.op = Op::Select;
        ins.ty = dst_ty;
        ins.args[0] = cond;
        ins.args[1] = tv;
        ins.args[2] = fv;
        ins.orig_pc = orig_pc;
        return m.add(ins_blk, ins);
    };
    auto emit_icmp = [&](CmpPred pred, ValueId a, ValueId b) -> ValueId {
        return emit_bin(Op::ICmp, Ty::B1, a, b, uint8_t(pred));
    };

    ValueId val_on_true = vm.def_val;
    if (!vm.cases.empty()) {
        // Fast path: 2-accumulator bit-slice mask synthesis when all keys fit in a 32-entry window and every
        // output value is a U32 Const32. Lowers on SM120 to dual-issued LOP3.LUT instructions with <=2 live
        // accumulator VGPRs, zero branches/BRX/BSSY/BSYNC, and constant latency across uniform & divergent warps.
        const uint32_t min_k = vm.cases.front().first;
        const uint32_t max_k = vm.cases.back().first;
        uint32_t base = (max_k < 32u) ? 0u : min_k;
        const uint64_t span = uint64_t(max_k) - uint64_t(base);
        uint32_t bits = 1;
        while (bits < 5 && (1u << bits) <= span)
            bits++;
        const uint32_t table_sz = 1u << bits;
        if (span < 32ull && uint64_t(base) + uint64_t(table_sz) > 0x100000000ull)
            base = uint32_t(0x100000000ull - uint64_t(table_sz));
        const bool fits_small = (uint64_t(max_k) - uint64_t(base) < uint64_t(table_sz)) && (table_sz <= 32u);

        bool emitted_bitslice = false;
        if (fits_small && dst_ty == Ty::U32) {
            uint32_t def_bits = 0;
            bool all_const = m.is_const32(vm.def_val, def_bits);
            uint32_t table_bits[32];
            for (uint32_t j = 0; j < table_sz; j++)
                table_bits[j] = def_bits;
            for (const auto& [k, v] : vm.cases) {
                uint32_t vb = 0;
                if (!m.is_const32(v, vb)) {
                    all_const = false;
                    break;
                }
                table_bits[k - base] = vb;
            }
            if (all_const) {
                std::unordered_map<uint32_t, uint32_t> mask_to_out;
                std::vector<uint32_t> order;
                for (uint32_t b = 0; b < 32; b++) {
                    uint32_t km = 0;
                    for (uint32_t j = 0; j < table_sz; j++) {
                        if (((table_bits[j] ^ def_bits) >> b) & 1u)
                            km |= (1u << j);
                    }
                    if (!km)
                        continue;
                    auto it = mask_to_out.find(km);
                    if (it == mask_to_out.end()) {
                        mask_to_out[km] = (1u << b);
                        order.push_back(km);
                    } else {
                        it->second |= (1u << b);
                    }
                }
                const ValueId idx = (base == 0) ? sel_x : emit_bin(Op::ISub, Ty::U32, sel_x, m.c32(base));
                const ValueId hot = emit_bin(Op::IShl, Ty::U32, m.c32(1u), idx);
                const ValueId czero = m.c32(0u);
                ValueId accs[2] = {czero, czero};
                for (size_t oi = 0; oi < order.size(); oi++) {
                    const uint32_t km = order[oi];
                    const uint32_t obits = mask_to_out[km];
                    const ValueId hit = emit_icmp(CmpPred::NE, emit_bin(Op::IAnd, Ty::U32, hot, m.c32(km)), czero);
                    ValueId& a = accs[oi & 1u];
                    const ValueId next = (a == czero) ? m.c32(obits) : emit_bin(Op::IOr, Ty::U32, a, m.c32(obits));
                    a = emit_sel(hit, next, a);
                }
                ValueId acc = accs[0];
                if (accs[1] != czero)
                    acc = (acc == czero) ? accs[1] : emit_bin(Op::IOr, Ty::U32, acc, accs[1]);
                if (def_bits != 0)
                    acc = emit_bin(Op::IXor, Ty::U32, acc, m.c32(def_bits));
                const ValueId in_rng = emit_icmp(CmpPred::LT, idx, m.c32(table_sz));
                val_on_true = emit_sel(in_rng, acc, vm.def_val);
                emitted_bitslice = true;
            }
        }

        if (!emitted_bitslice) {
            // General fallback for arbitrary sparse 32-bit keys, F32 outputs, or symbolic old_v entries:
            // balanced binary search Op::Select tree (contiguous runs use LT + single range check).
            auto build_contig = [&](auto&& self, size_t lo, size_t hi) -> ValueId {
                if (hi - lo == 1)
                    return vm.cases[lo].second;
                const size_t mid = lo + (hi - lo) / 2;
                const ValueId lv = self(self, lo, mid);
                const ValueId rv = self(self, mid, hi);
                if (lv == rv)
                    return lv;
                const ValueId lt = emit_icmp(CmpPred::LT, sel_x, m.c32(vm.cases[mid].first));
                return emit_sel(lt, lv, rv);
            };
            auto build_sparse = [&](auto&& self, size_t lo, size_t hi) -> ValueId {
                if (hi - lo == 1) {
                    const ValueId eq = emit_icmp(CmpPred::EQ, sel_x, m.c32(vm.cases[lo].first));
                    return emit_sel(eq, vm.cases[lo].second, vm.def_val);
                }
                const uint32_t k_lo = vm.cases[lo].first;
                const uint32_t k_hi = vm.cases[hi - 1].first;
                const uint64_t count = uint64_t(hi - lo);
                if (uint64_t(k_hi) - uint64_t(k_lo) + 1ull == count && uint64_t(k_lo) + count <= 0x100000000ull) {
                    const ValueId inner = build_contig(build_contig, lo, hi);
                    const ValueId idx = (k_lo == 0) ? sel_x : emit_bin(Op::ISub, Ty::U32, sel_x, m.c32(k_lo));
                    const ValueId in_rng = emit_icmp(CmpPred::LT, idx, m.c32(uint32_t(count)));
                    return emit_sel(in_rng, inner, vm.def_val);
                }
                const size_t mid = lo + (hi - lo) / 2;
                const ValueId lv = self(self, lo, mid);
                const ValueId rv = self(self, mid, hi);
                if (lv == rv)
                    return lv;
                const ValueId lt = emit_icmp(CmpPred::LT, sel_x, m.c32(vm.cases[mid].first));
                return emit_sel(lt, lv, rv);
            };
            val_on_true = build_sparse(build_sparse, 0, vm.cases.size());
        }
    }

    return emit_sel(entry_b1, val_on_true, old_v);
}

bool collapse_const_exec_cascades(IrModule& m, const Cfg& g) {
    if (g.irreducible_edges != 0 || m.blocks.size() < 5 || m.rpo.empty())
        return false;

    // Fast path: a cascade with >=3 branched steps + leaf gives its join block J >= 4 predecessors.
    bool any_big_join = false;
    for (BlockId b : m.rpo) {
        if (!m.blocks[b].dead && m.blocks[b].preds.size() >= 4) {
            any_big_join = true;
            break;
        }
    }
    if (!any_big_join)
        return false;

    const uint32_t nb = uint32_t(m.blocks.size());
    const size_t ni0 = m.insts.size();
    std::vector<uint32_t> pos(ni0, 0);
    for (BlockId b : m.rpo) {
        if (m.blocks[b].dead)
            continue;
        uint32_t p = 1;
        for (ValueId id : m.blocks[b].body)
            if (id < ni0)
                pos[id] = p++;
        if (m.blocks[b].term && m.blocks[b].term < ni0)
            pos[m.blocks[b].term] = p++;
    }

    const std::vector<uint8_t> live = compute_live_insts(m);
    std::vector<std::vector<ValueId>> users;
    std::vector<uint8_t> escapes_shell;
    build_use_lists(m, users, escapes_shell, &live);

    std::vector<uint8_t> region_boundary(nb, 0);
    for (const LockstepRegion& r : m.regions) {
        if (r.entry < nb)
            region_boundary[r.entry] = 1;
        if (r.exit < nb)
            region_boundary[r.exit] = 1;
    }

    std::vector<uint8_t> claimed(nb, 0);
    bool ever_changed = false;

    for (BlockId bb0 : m.rpo) {
        if (bb0 >= nb || m.blocks[bb0].dead || claimed[bb0])
            continue;

        ValueId m1 = 0, ma0 = 0, lnot0 = 0;
        BlockId active1 = 0, J = 0;
        bool taken_is_skip0 = false;
        if (!match_maskany_cbr(m, bb0, m1, ma0, lnot0, active1, J, taken_is_skip0))
            continue;
        if (J == bb0 || J >= nb || m.blocks[J].dead || m.blocks[J].preds.size() < 4 || g.dominates(J, bb0))
            continue;

        // Follow the single-predecessor chain bb_1 -> bb_2 -> ... -> bb_{n-1} -> bb_n -> J.
        std::vector<BlockId> interior;
        std::vector<ValueId> step_masks{m1}; // step_masks[i] = M_{i+1} tested at bb_i (0 <= i <= n-1)
        std::vector<ValueId> step_ma{ma0};
        std::vector<ValueId> step_lnot{lnot0};
        std::vector<uint8_t> in_interior(nb, 0);
        BlockId cur = active1;
        bool chain_ok = true;
        while (true) {
            if (cur >= nb || cur == 0 || cur == bb0 || cur == J || m.blocks[cur].dead || claimed[cur] ||
                in_interior[cur] || region_boundary[cur] || m.blocks[cur].region_id != m.blocks[bb0].region_id ||
                m.blocks[cur].preds.size() != 1 || !m.blocks[cur].phis.empty()) {
                chain_ok = false;
                break;
            }
            const BlockId want_pred = interior.empty() ? bb0 : interior.back();
            if (m.blocks[cur].preds[0] != want_pred) {
                chain_ok = false;
                break;
            }
            in_interior[cur] = 1;
            interior.push_back(cur);
            if (interior.size() > 128) {
                chain_ok = false;
                break;
            }

            const ValueId tid = m.blocks[cur].term;
            if (!tid) {
                chain_ok = false;
                break;
            }
            const IrInst& tm = m.insts[tid];
            if (tm.op == Op::Branch) {
                if (BlockId(tm.imm) != J || m.blocks[cur].succs.size() != 1 || m.blocks[cur].succs[0] != J)
                    chain_ok = false;
                break;
            }
            ValueId mi = 0, mai = 0, lnoti = 0;
            BlockId next_act = 0, next_skip = 0;
            bool tis = false;
            if (!match_maskany_cbr(m, cur, mi, mai, lnoti, next_act, next_skip, tis) || next_skip != J) {
                chain_ok = false;
                break;
            }
            step_masks.push_back(mi);
            step_ma.push_back(mai);
            step_lnot.push_back(lnoti);
            cur = next_act;
        }
        // Require at least 3 branched steps (bb0, bb1, bb2) + leaf bb3 -> interior.size() >= 3.
        if (!chain_ok || interior.size() < 3)
            continue;

        // Resolve E_1 (per-lane B1 equivalent to M_1 dominating bb0) if already available.
        ValueId entry_b1 = 0;
        if (m.insts[m1].op == Op::MaskFromLane && m.insts[m1].args[0]) {
            const ValueId cand_b1 = strip_copy(m, m.insts[m1].args[0]);
            if (cand_b1 < ni0 && val_dom_block(m, g, pos, cand_b1, bb0))
                entry_b1 = cand_b1;
        }

        // Exact symbolic evaluation over all interior blocks bb_1..bb_n.
        ValueId sel_x = 0;
        std::unordered_map<ValueId, B1Expr> b1_env;
        std::unordered_map<ValueId, B1Expr> mask_env;
        std::unordered_map<ValueId, ValExpr> val_env;
        mask_env[m1] = {KeySet::all(), KeySet::empty()};
        if (entry_b1)
            b1_env[entry_b1] = {KeySet::all(), KeySet::empty()};

        auto is_interior_val = [&](ValueId v) -> bool {
            if (!v || v >= ni0)
                return false;
            const IrInst& vi = m.insts[v];
            if (is_hoisted_op(vi.op) && pos[v] == 0)
                return false;
            return vi.block < nb && in_interior[vi.block];
        };

        auto eval_b1 = [&](ValueId v, B1Expr& out) -> bool {
            v = strip_copy(m, v);
            if (!v || v >= ni0)
                return false;
            if (auto it = b1_env.find(v); it != b1_env.end()) {
                out = it->second;
                return true;
            }
            bool cb = false;
            if (m.is_const_bool(v, cb)) {
                out = cb ? B1Expr{KeySet::all(), KeySet::all()} : B1Expr{KeySet::empty(), KeySet::empty()};
                return true;
            }
            if (is_interior_val(v))
                return false;
            if (!val_dom_block(m, g, pos, v, bb0))
                return false;
            pred::ImpState st_eq;
            if (pred::b1_equiv_mask_impl(m, v, m1, 0, st_eq)) {
                if (!entry_b1)
                    entry_b1 = v;
                out = {KeySet::all(), KeySet::empty()};
                b1_env[v] = out;
                return true;
            }
            return false;
        };

        auto eval_mask = [&](ValueId v, B1Expr& out) -> bool {
            v = strip_copy(m, v);
            if (!v || v >= ni0)
                return false;
            if (auto it = mask_env.find(v); it != mask_env.end()) {
                out = it->second;
                return true;
            }
            bool cm = false;
            if (m.is_const_mask(v, cm)) {
                out = cm ? B1Expr{KeySet::all(), KeySet::all()} : B1Expr{KeySet::empty(), KeySet::empty()};
                return true;
            }
            return false;
        };

        auto eval_val = [&](ValueId v, Ty want_ty, ValExpr& out) -> bool {
            v = strip_copy(m, v);
            if (!v || v >= ni0 || m.insts[v].ty != want_ty)
                return false;
            if (auto it = val_env.find(v); it != val_env.end()) {
                out = it->second;
                return true;
            }
            if (is_interior_val(v))
                return false;
            if (!val_dom_block(m, g, pos, v, bb0))
                return false;
            out = {want_ty, {v, {}}, {v, {}}};
            return true;
        };

        bool pure_ok = true;
        for (size_t idx = 0; idx < interior.size() && pure_ok; idx++) {
            const BlockId blk = interior[idx];
            const bool is_leaf = (idx + 1 == interior.size());
            const ValueId allowed_ma = is_leaf ? 0 : step_ma[idx + 1];
            const ValueId allowed_lnot = is_leaf ? 0 : step_lnot[idx + 1];
            const ValueId blk_term = m.blocks[blk].term;

            for (ValueId id : m.blocks[blk].body) {
                const IrInst& ins = m.insts[id];
                if (ins.flags & IF_Dead)
                    continue;
                if (id < escapes_shell.size() && escapes_shell[id]) {
                    pure_ok = false;
                    break;
                }
                if (!is_pure_op(ins.op)) {
                    pure_ok = false;
                    break;
                }
                if (id >= live.size() || !live[id])
                    continue;

                // Every live user of an interior instruction must stay inside interior or feed a Phi in J.
                for (ValueId usr : users[id]) {
                    const IrInst& ui = m.insts[usr];
                    if (ui.block >= nb) {
                        pure_ok = false;
                        break;
                    }
                    if (!in_interior[ui.block] && !(ui.block == J && ui.op == Op::Phi)) {
                        pure_ok = false;
                        break;
                    }
                }
                if (!pure_ok)
                    break;

                switch (ins.op) {
                case Op::Copy: {
                    if (ins.ty == Ty::B1) {
                        B1Expr e;
                        if (!eval_b1(ins.args[0], e)) {
                            pure_ok = false;
                            break;
                        }
                        b1_env[id] = std::move(e);
                    } else if (ins.ty == Ty::Mask) {
                        B1Expr e;
                        if (!eval_mask(ins.args[0], e)) {
                            pure_ok = false;
                            break;
                        }
                        mask_env[id] = std::move(e);
                    } else if (ins.ty == Ty::U32 || ins.ty == Ty::F32) {
                        ValExpr e;
                        if (!eval_val(ins.args[0], ins.ty, e)) {
                            pure_ok = false;
                            break;
                        }
                        val_env[id] = std::move(e);
                    } else {
                        pure_ok = false;
                    }
                    break;
                }
                case Op::ICmp: {
                    const CmpPred pred = CmpPred(ins.sub & 0xfu);
                    if (pred != CmpPred::EQ && pred != CmpPred::NE) {
                        pure_ok = false;
                        break;
                    }
                    const ValueId a0 = strip_copy(m, ins.args[0]);
                    const ValueId a1 = strip_copy(m, ins.args[1]);
                    uint32_t kval = 0;
                    ValueId var = 0;
                    if (m.is_const32(a0, kval) && m.insts[a0].ty == Ty::U32 && !m.is_const32(a1, kval)) {
                        m.is_const32(a0, kval);
                        var = a1;
                    } else if (m.is_const32(a1, kval) && m.insts[a1].ty == Ty::U32 && !m.is_const32(a0, kval)) {
                        m.is_const32(a1, kval);
                        var = a0;
                    } else {
                        pure_ok = false;
                        break;
                    }
                    if (!var || var >= ni0 || m.insts[var].ty != Ty::U32 || is_interior_val(var) ||
                        !val_dom_block(m, g, pos, var, bb0)) {
                        pure_ok = false;
                        break;
                    }
                    if (!sel_x)
                        sel_x = var;
                    else if (sel_x != var) {
                        pure_ok = false;
                        break;
                    }
                    const KeySet ks = (pred == CmpPred::EQ) ? KeySet::single(kval) : KeySet::except(kval);
                    b1_env[id] = {ks, ks};
                    break;
                }
                case Op::LNot: {
                    if (id == allowed_lnot && strip_copy(m, ins.args[0]) == allowed_ma) {
                        // Only allowed as the step terminator's negation of MaskAny.
                        if (users[id].size() != 1 || users[id][0] != blk_term)
                            pure_ok = false;
                        break;
                    }
                    B1Expr a;
                    if (!eval_b1(ins.args[0], a)) {
                        pure_ok = false;
                        break;
                    }
                    b1_env[id] = {ks_not(a.on_t), ks_not(a.on_f)};
                    break;
                }
                case Op::LAnd:
                case Op::LOr:
                case Op::LXor: {
                    B1Expr a, b;
                    if (!eval_b1(ins.args[0], a) || !eval_b1(ins.args[1], b)) {
                        pure_ok = false;
                        break;
                    }
                    const int okind = (ins.op == Op::LAnd) ? 0 : (ins.op == Op::LOr ? 1 : 2);
                    B1Expr r;
                    if (!ks_binop(a.on_t, b.on_t, okind, r.on_t) || !ks_binop(a.on_f, b.on_f, okind, r.on_f)) {
                        pure_ok = false;
                        break;
                    }
                    b1_env[id] = std::move(r);
                    break;
                }
                case Op::MaskFromLane: {
                    B1Expr a;
                    if (!eval_b1(ins.args[0], a)) {
                        pure_ok = false;
                        break;
                    }
                    mask_env[id] = std::move(a);
                    break;
                }
                case Op::MaskLaneBit: {
                    B1Expr a;
                    if (!eval_mask(ins.args[0], a)) {
                        pure_ok = false;
                        break;
                    }
                    b1_env[id] = std::move(a);
                    break;
                }
                case Op::MaskNot: {
                    B1Expr a;
                    if (!eval_mask(ins.args[0], a)) {
                        pure_ok = false;
                        break;
                    }
                    mask_env[id] = {ks_not(a.on_t), ks_not(a.on_f)};
                    break;
                }
                case Op::MaskAnd:
                case Op::MaskOr:
                case Op::MaskXor:
                case Op::MaskAndN2: {
                    B1Expr a, b;
                    if (!eval_mask(ins.args[0], a) || !eval_mask(ins.args[1], b)) {
                        pure_ok = false;
                        break;
                    }
                    if (ins.op == Op::MaskAndN2) {
                        b.on_t = ks_not(b.on_t);
                        b.on_f = ks_not(b.on_f);
                    }
                    const int okind = (ins.op == Op::MaskOr) ? 1 : (ins.op == Op::MaskXor ? 2 : 0);
                    B1Expr r;
                    if (!ks_binop(a.on_t, b.on_t, okind, r.on_t) || !ks_binop(a.on_f, b.on_f, okind, r.on_f)) {
                        pure_ok = false;
                        break;
                    }
                    mask_env[id] = std::move(r);
                    break;
                }
                case Op::MaskAny: {
                    const ValueId exp_usr = allowed_lnot ? allowed_lnot : blk_term;
                    if (id != allowed_ma || users[id].size() != 1 || users[id][0] != exp_usr)
                        pure_ok = false;
                    break;
                }
                case Op::LaneSelect:
                case Op::Select: {
                    if (ins.ty != Ty::U32 && ins.ty != Ty::F32) {
                        pure_ok = false;
                        break;
                    }
                    B1Expr c;
                    ValExpr tv, fv;
                    if (!eval_b1(ins.args[0], c) || !eval_val(ins.args[1], ins.ty, tv) ||
                        !eval_val(ins.args[2], ins.ty, fv)) {
                        pure_ok = false;
                        break;
                    }
                    ValExpr r;
                    r.ty = ins.ty;
                    if (!vm_select(c.on_t, tv.on_t, fv.on_t, r.on_t) || !vm_select(c.on_f, tv.on_f, fv.on_f, r.on_f)) {
                        pure_ok = false;
                        break;
                    }
                    val_env[id] = std::move(r);
                    break;
                }
                default:
                    pure_ok = false;
                    break;
                }
            }
        }
        if (!pure_ok || !sel_x)
            continue;

        // Resolve exact B1Expr for every step branch mask M_1..M_n.
        std::vector<B1Expr> step_R(step_masks.size());
        bool masks_ok = true;
        for (size_t i = 0; i < step_masks.size(); i++) {
            if (!eval_mask(step_masks[i], step_R[i])) {
                masks_ok = false;
                break;
            }
        }
        if (!masks_ok)
            continue;

        // Complete enumeration of ALL live Phis at J:
        //   - Invariant Phis across {bb_0, bb_1, ..., bb_n} need no change.
        //   - Exactly one constant-valued U32/F32 Phi may vary across the cascade, and must pass exact
        //     `vm_agrees_when_false` on EVERY early exit m = 0..n-1 and preserve `old_v` on `!E_1`.
        struct PhiRewrite {
            ValueId phi_id = 0;
            size_t bb0_slot = 0;
            ValueId old_v = 0;
            Ty ty = Ty::Void;
            ValMap on_t;
        };
        std::vector<PhiRewrite> rewrites;
        bool phis_ok = true;

        std::vector<BlockId> chain_preds;
        chain_preds.reserve(interior.size() + 1);
        chain_preds.push_back(bb0);
        for (BlockId x : interior)
            chain_preds.push_back(x);

        for (ValueId pid : m.blocks[J].phis) {
            const IrInst& pi = m.insts[pid];
            if ((pi.flags & IF_Dead) || pid >= live.size() || !live[pid])
                continue;

            std::vector<ValueId> in_vals(chain_preds.size(), 0);
            size_t bb0_slot = SIZE_MAX;
            for (size_t k = 0; k + 1 < pi.extra.size(); k += 2) {
                const BlockId pr = pi.extra[k + 1];
                if (pr == bb0) {
                    in_vals[0] = pi.extra[k];
                    bb0_slot = k;
                } else if (pr < nb && in_interior[pr]) {
                    for (size_t j = 0; j < interior.size(); j++) {
                        if (interior[j] == pr) {
                            in_vals[j + 1] = pi.extra[k];
                            break;
                        }
                    }
                }
            }
            if (bb0_slot == SIZE_MAX) {
                phis_ok = false;
                break;
            }
            bool all_same = true;
            for (size_t j = 0; j < in_vals.size(); j++) {
                if (!in_vals[j]) {
                    phis_ok = false;
                    break;
                }
                if (in_vals[j] != in_vals[0])
                    all_same = false;
            }
            if (!phis_ok)
                break;
            if (all_same)
                continue;

            // Non-invariant live-out Phi: reject Mask/B1/U64/etc. and reject secondary live-out vector Phis.
            if ((pi.ty != Ty::U32 && pi.ty != Ty::F32) || !rewrites.empty()) {
                phis_ok = false;
                break;
            }

            std::vector<ValExpr> exprs(in_vals.size());
            for (size_t j = 0; j < in_vals.size(); j++) {
                if (!eval_val(in_vals[j], pi.ty, exprs[j])) {
                    phis_ok = false;
                    break;
                }
            }
            if (!phis_ok)
                break;

            const ValueId old_v = strip_copy(m, in_vals[0]);
            const ValExpr& leaf_e = exprs.back();
            // Inactive lanes (`!E_1`) must identically preserve `old_v` for all x.
            if (leaf_e.on_f.def_val != old_v || !leaf_e.on_f.cases.empty()) {
                phis_ok = false;
                break;
            }
            // Every early exit m in 0..n-1 must agree with leaf_e wherever R_{m+1}(E_1, x) == false.
            for (size_t em = 0; em < step_R.size(); em++) {
                if (!vm_agrees_when_false(step_R[em].on_t, exprs[em].on_t, leaf_e.on_t) ||
                    !vm_agrees_when_false(step_R[em].on_f, exprs[em].on_f, leaf_e.on_f)) {
                    phis_ok = false;
                    break;
                }
            }
            if (!phis_ok)
                break;

            // Every output on `E_1 == true` must be either a Const32 or `old_v`.
            auto is_const_or_old = [&](ValueId v) -> bool {
                uint32_t dummy = 0;
                return v == old_v || (v < ni0 && m.is_const32(v, dummy));
            };
            if (!is_const_or_old(leaf_e.on_t.def_val)) {
                phis_ok = false;
                break;
            }
            for (const auto& [k, v] : leaf_e.on_t.cases) {
                if (!is_const_or_old(v)) {
                    phis_ok = false;
                    break;
                }
            }
            if (!phis_ok)
                break;

            rewrites.push_back({pid, bb0_slot, old_v, pi.ty, leaf_e.on_t});
        }
        if (!phis_ok || rewrites.empty())
            continue;

        // Verified 100% sound! Claim interior blocks and rewrite bb0 -> J.
        claimed[bb0] = 1;
        for (BlockId x : interior)
            claimed[x] = 1;

        const uint32_t orig_pc = m.insts[m.blocks[bb0].term].orig_pc;
        if (!entry_b1) {
            std::vector<ValueId> tmp_emitted;
            entry_b1 = materialize_lane_bit(m, bb0, m1, tmp_emitted, 0);
        }
        for (const PhiRewrite& rw : rewrites) {
            const ValueId lookup_v = emit_cascade_lookup(m, bb0, orig_pc, sel_x, entry_b1, rw.old_v, rw.ty, rw.on_t);
            m.insts[rw.phi_id].extra[rw.bb0_slot] = lookup_v;
        }
        // Redirect bb0's CondBranch directly to J via a constant boolean so verify_ir stays valid immediately and
        // `prune_const_branches` eliminates bb_1..bb_n cleanly.
        IrInst& tm0 = m.insts[m.blocks[bb0].term];
        tm0.args[0] = m.cbool(taken_is_skip0);
        ever_changed = true;
    }

    return ever_changed;
}

} // namespace xlat::ir::exec_rbw_detail
