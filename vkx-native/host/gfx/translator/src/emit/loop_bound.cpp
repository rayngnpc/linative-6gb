// Which loops the game's loop guard (Input::loop_guard_faults) counts: every loop but one whose trip count its own
// code bounds. A loop is bounded when one block of it that runs once on every iteration (it dominates the loop's one
// back edge and lies in no inner loop) ends in a branch on SCC that leaves the loop, the SCC from `s_cmp`/`s_cmpk` of
// a scalar counter against a constant or a scalar register the loop does not write, and the counter is written in the
// loop once, by `s_add`/`s_sub`/`s_addk` of a constant, in a block that also runs once on every iteration. The counter
// then moves by the step on every iteration, so the compare that keeps the loop going fails within
// (bound - start) / step iterations; a bound it could step over (a wrap, `!=`, `<=` a register) is not accepted. Loops
// left on a value read from memory, on a lane's own condition (vcc, exec) or on anything else keep the counter.
#include "emit/loop_bound.h"

#include "emit/dests.h"

#include <cstdint>

namespace xlat {

namespace {

enum Rel : uint8_t { r_eq, r_ne, r_gt, r_ge, r_lt, r_le, r_none };

// The compare's relation and signedness, and its two operands (a register or an immediate's value).
bool compare_of(const Inst& i, Rel& rel, bool& is_signed, uint16_t& a, uint16_t& b, uint32_t& kb) {
    static const Rel rels[6] = {r_eq, r_ne, r_gt, r_ge, r_lt, r_le};
    if (i.op >= I_s_cmp_eq_i32 && i.op <= I_s_cmp_le_u32) {
        const int k = i.op - I_s_cmp_eq_i32;
        rel = rels[k % 6], is_signed = k < 6, a = i.src[0], b = i.src[1];
        return true;
    }
    if (i.op >= I_s_cmpk_eq_i32 && i.op <= I_s_cmpk_le_u32) {
        const int k = i.op - I_s_cmpk_eq_i32;
        rel = rels[k % 6], is_signed = k < 6;
        a = i.dst != kNone ? i.dst : i.src[0], b = kLiteral;
        kb = is_signed ? uint32_t(int32_t(int16_t(i.simm16()))) : i.simm16();
        return true;
    }
    return false;
}

Rel mirror(Rel r) { // a op b == b mirror(op) a
    switch (r) {
    case r_gt:
        return r_lt;
    case r_ge:
        return r_le;
    case r_lt:
        return r_gt;
    case r_le:
        return r_ge;
    default:
        return r;
    }
}

Rel negate(Rel r) {
    static const Rel n[6] = {r_ne, r_eq, r_le, r_lt, r_ge, r_gt};
    return r == r_none ? r : n[r];
}

bool value_of(const Inst& i, uint16_t r, uint32_t& v) {
    if (r == kLiteral) {
        v = i.lit;
        return true;
    }
    return inline_const(r, v) && !(r >= 240 && r <= 248);
}

// The counter's step when `i` is `c = c +/- constant` (else 0).
int64_t step_of(const Inst& i, uint16_t c) {
    uint32_t k = 0;
    if (i.dst != c)
        return 0;
    switch (i.op) {
    case I_s_addk_i32:
        return int16_t(i.simm16());
    case I_s_add_u32:
    case I_s_add_i32:
        if (i.src[0] == c && value_of(i, i.src[1], k))
            return int32_t(k);
        if (i.src[1] == c && value_of(i, i.src[0], k))
            return int32_t(k);
        return 0;
    case I_s_sub_u32:
    case I_s_sub_i32:
        return i.src[0] == c && value_of(i, i.src[1], k) ? -int64_t(int32_t(k)) : 0;
    default:
        return 0;
    }
}

// Whether `c rel bound` keeping the loop going, with `c` moved by `step` each iteration, must fail: the counter
// moves toward the bound and cannot pass it by wrapping. `bound` is known when `known`.
bool terminates(Rel rel, bool is_signed, int64_t step, bool known, uint32_t bound) {
    if (rel == r_eq) // true at most once: the counter moves on
        return step != 0;
    if (rel == r_ne || rel == r_none || step == 0)
        return false;
    const bool up = rel == r_lt || rel == r_le;
    if (up != (step > 0))
        return false;
    if (!known) // a register: only a strict compare stepped by one reaches it exactly
        return (rel == r_lt || rel == r_gt) && (step == 1 || step == -1);
    const int64_t lo = is_signed ? int64_t(INT32_MIN) : 0, hi = is_signed ? int64_t(INT32_MAX) : int64_t(UINT32_MAX);
    const int64_t b = is_signed ? int64_t(int32_t(bound)) : int64_t(bound);
    switch (rel) { // the last value that keeps the loop going, moved once more, stays in range
    case r_lt:
        return b - 1 + step <= hi;
    case r_le:
        return b + step <= hi;
    case r_gt:
        return b + 1 + step >= lo;
    case r_ge:
        return b + step >= lo;
    default:
        return false;
    }
}

// Whether a pre-header branch proving `bound erel ek` on entry guarantees `c` starting at `start` and stepping by
// `step` (+1 or -1) hits `bound` via `c != bound` without wrapping 2^32.
bool ne_entry_excludes_miss(int64_t step, uint32_t start, Rel erel, bool esgn, uint32_t ek) {
    if (step == 1) {
        if (start == 0) {
            if (erel == r_ne && ek == 0)
                return true;
            if (erel == r_gt && (ek == 0 || (!esgn ? true : int32_t(ek) >= 0)))
                return true;
            if (erel == r_ge && (!esgn ? ek >= 1 : int32_t(ek) >= 1))
                return true;
            return false;
        }
        if (!esgn)
            return (erel == r_gt && ek >= start) || (erel == r_ge && ek > start);
        return int32_t(start) >= 0 &&
               ((erel == r_gt && int32_t(ek) >= int32_t(start)) || (erel == r_ge && int32_t(ek) > int32_t(start)));
    }
    if (step == -1) {
        if (start == UINT32_MAX) {
            if (erel == r_ne && ek == UINT32_MAX)
                return true;
            if (!esgn && ((erel == r_lt && ek == UINT32_MAX) || (erel == r_le && ek < UINT32_MAX)))
                return true;
            return false;
        }
        if (!esgn)
            return (erel == r_lt && ek <= start) || (erel == r_le && ek < start);
        return (erel == r_lt && int32_t(ek) <= int32_t(start)) || (erel == r_le && int32_t(ek) < int32_t(start));
    }
    return false;
}

// Constant scalar move `c = k` (else false).
bool const_init_of(const Inst& i, uint16_t c, uint32_t& out) {
    if (i.dst != c)
        return false;
    if (i.op == I_s_mov_b32)
        return value_of(i, i.src[0], out);
    if (i.op == I_s_movk_i32) {
        out = uint32_t(int32_t(int16_t(i.simm16())));
        return true;
    }
    return false;
}

// Proves a loop left on `c != bound` (with `c` stepped by +/-1 once per iteration and `bound` a loop-invariant scalar
// register) is bounded: on every non-loop entry path into `h`, `c` is set to a constant `start` and a dominating entry
// branch on `bound` excludes the miss value (e.g. `c = 0` with `bound != 0` checked on entry).
bool ne_loop_bounded_by_entry(const Decoded& d, const Cfg& g, int wave, uint32_t h, const std::vector<uint8_t>& in,
                              uint16_t counter, uint16_t bound, int64_t step) {
    if (step != 1 && step != -1)
        return false;
    const Cfg::Block& H = g.blocks[h];
    uint32_t entries = 0;
    for (uint32_t pi = 0; pi < H.npred; pi++) {
        const uint32_t p = g.pred[H.pred_at + pi];
        if (in[p])
            continue;
        entries++;
        bool has_start = false, counter_clobbered = false, bound_clobbered = false;
        uint32_t start = 0;
        struct Guard {
            Rel rel;
            bool sgn;
            uint32_t k;
        };
        std::vector<Guard> guards;
        uint32_t cur = p, child = h;
        for (int depth = 0; depth < 8; depth++) {
            const Cfg::Block& B = g.blocks[cur];
            // Check if the branch ending `cur` into `child` constrains `bound` (when `bound` is not written after).
            if (!bound_clobbered && B.nsucc == 2) {
                const Inst& br = d.insts[B.last];
                const uint32_t taken = g.succ[B.succ_at], fall = g.succ[B.succ_at + 1];
                if ((br.op == I_s_cbranch_scc0 || br.op == I_s_cbranch_scc1) && taken != fall &&
                    (child == taken || child == fall)) {
                    const Inst* ecmp = nullptr;
                    bool b_written_after = false;
                    for (uint32_t k = B.last; k-- > B.first && !ecmp;) {
                        bool scc = false, wb = false;
                        for_dests(d.insts[k], wave, [&](uint16_t r, int n, bool) {
                            if (r == kSccB)
                                scc = true;
                            if (d.insts[k].op >= I_s_cmpk_eq_i32 && d.insts[k].op <= I_s_cmpk_le_u32 && r != kSccB)
                                return;
                            for (int j = 0; j < n; j++)
                                if (r + j == bound)
                                    wb = true;
                        });
                        if (scc)
                            ecmp = &d.insts[k];
                        else if (wb)
                            b_written_after = true;
                    }
                    if (ecmp && !b_written_after) {
                        Rel erel = r_none;
                        bool esgn = false;
                        uint16_t ea = kNone, eb = kNone;
                        uint32_t ekb = 0;
                        if (compare_of(*ecmp, erel, esgn, ea, eb, ekb)) {
                            if (ea != bound) {
                                std::swap(ea, eb);
                                erel = mirror(erel);
                            }
                            uint32_t ek = ekb;
                            const bool eknown = ecmp->fmt == Fmt::SOPK || value_of(*ecmp, eb, ek);
                            if (ea == bound && eknown) {
                                const bool holds_true = (br.op == I_s_cbranch_scc1) == (child == taken);
                                if (!holds_true)
                                    erel = negate(erel);
                                guards.push_back({erel, esgn, ek});
                            }
                        }
                    }
                }
            }
            // Scan `cur` backwards for writes to `counter` and `bound`.
            for (uint32_t k = B.last + 1; k-- > B.first;) {
                const Inst& ins = d.insts[k];
                bool wc = false, wb = false;
                for_dests(ins, wave, [&](uint16_t r, int n, bool) {
                    if (ins.op >= I_s_cmpk_eq_i32 && ins.op <= I_s_cmpk_le_u32 && r != kSccB)
                        return;
                    for (int j = 0; j < n; j++) {
                        if (r + j == counter)
                            wc = true;
                        if (r + j == bound)
                            wb = true;
                    }
                });
                if (wc && !has_start && !counter_clobbered) {
                    if (const_init_of(ins, counter, start))
                        has_start = true;
                    else
                        counter_clobbered = true;
                }
                if (wb)
                    bound_clobbered = true;
            }
            if (has_start && !guards.empty()) {
                bool ok = false;
                for (const Guard& gd : guards)
                    ok |= ne_entry_excludes_miss(step, start, gd.rel, gd.sgn, gd.k);
                if (ok)
                    break;
            }
            if (B.npred != 1)
                break;
            const uint32_t next = g.pred[B.pred_at];
            if (in[next] || next == cur)
                break;
            child = cur;
            cur = next;
        }
        bool entry_ok = false;
        if (has_start)
            for (const Guard& gd : guards)
                entry_ok |= ne_entry_excludes_miss(step, start, gd.rel, gd.sgn, gd.k);
        if (!entry_ok)
            return false;
    }
    return entries > 0;
}

} // namespace

std::vector<uint8_t> loops_needing_guard(const Decoded& d, const Cfg& g, int wave) {
    const uint32_t nb = uint32_t(g.blocks.size());
    std::vector<uint8_t> need(nb, 0);
    // Natural loops: the blocks that reach a back edge's source without passing the header.
    std::vector<std::vector<uint32_t>> body(nb);
    std::vector<uint32_t> latches(nb, ~0u), nlatch(nb, 0), innermost(nb, ~0u), size(nb, 0);
    std::vector<uint8_t> in(nb);
    std::vector<uint32_t> work;
    for (uint64_t e : g.back) {
        const uint32_t from = uint32_t(e >> 32), h = uint32_t(e);
        need[h] = 1;
        latches[h] = from;
        nlatch[h]++;
    }
    for (uint32_t h = 0; h < nb; h++) {
        if (!nlatch[h])
            continue;
        std::fill(in.begin(), in.end(), 0);
        in[h] = 1;
        work.clear();
        for (uint64_t e : g.back)
            if (uint32_t(e) == h && !in[uint32_t(e >> 32)])
                in[uint32_t(e >> 32)] = 1, work.push_back(uint32_t(e >> 32));
        while (!work.empty()) {
            const uint32_t b = work.back();
            work.pop_back();
            const Cfg::Block& B = g.blocks[b];
            for (uint32_t k = 0; k < B.npred; k++)
                if (const uint32_t p = g.pred[B.pred_at + k]; !in[p])
                    in[p] = 1, work.push_back(p);
        }
        for (uint32_t b = 0; b < nb; b++)
            if (in[b])
                body[h].push_back(b);
        size[h] = uint32_t(body[h].size());
    }
    for (uint32_t h = 0; h < nb; h++)
        for (uint32_t b : body[h])
            if (innermost[b] == ~0u || size[h] < size[innermost[b]])
                innermost[b] = h;
    for (uint32_t h = 0; h < nb; h++) {
        if (nlatch[h] != 1)
            continue;
        const uint32_t L = latches[h];
        std::fill(in.begin(), in.end(), 0);
        for (uint32_t b : body[h])
            in[b] = 1;
        // the scalar registers the loop writes: how often, and the last writer seen
        uint8_t writes[128] = {};
        uint32_t writer[128] = {};
        for (uint32_t b : body[h])
            for (uint32_t k = g.blocks[b].first; k <= g.blocks[b].last; k++)
                for_dests(d.insts[k], wave, [&](uint16_t r, int n, bool) {
                    if (d.insts[k].op >= I_s_cmpk_eq_i32 && d.insts[k].op <= I_s_cmpk_le_u32 && r != kSccB)
                        return; // s_cmpk's register is in its sdst field, and is read
                    for (int j = 0; j < n; j++)
                        if (r + j < 128 && writes[r + j] < 2)
                            writes[r + j]++, writer[r + j] = k;
                });
        auto every_iteration = [&](uint32_t b) { return innermost[b] == h && g.dominates(b, L); };
        bool bounded = false;
        for (uint32_t x : body[h]) {
            const Cfg::Block& X = g.blocks[x];
            const Inst& br = d.insts[X.last];
            if (bounded || X.nsucc != 2 || (br.op != I_s_cbranch_scc0 && br.op != I_s_cbranch_scc1) ||
                !every_iteration(x))
                continue;
            const uint32_t taken = g.succ[X.succ_at], fall = g.succ[X.succ_at + 1];
            if (in[taken] == in[fall])
                continue; // one way must leave the loop
            // the compare that set SCC: the last SCC writer before the branch, in this block
            const Inst* cmp = nullptr;
            for (uint32_t k = X.last; k-- > X.first && !cmp;) {
                bool scc = false;
                for_dests(d.insts[k], wave, [&](uint16_t r, int, bool) { scc |= r == kSccB; });
                if (scc)
                    cmp = &d.insts[k];
            }
            Rel rel = r_none;
            bool sgn = false;
            uint16_t a = kNone, b = kNone;
            uint32_t kb = 0;
            if (!cmp || !compare_of(*cmp, rel, sgn, a, b, kb))
                continue;
            if (!(a < 128 && writes[a] == 1)) { // the counter on the left
                std::swap(a, b);
                rel = mirror(rel);
            }
            if (!(a < 128 && writes[a] == 1))
                continue;
            const bool on_true = (br.op == I_s_cbranch_scc1) == bool(in[taken]); // the loop goes on when SCC is 1
            if (!on_true)
                rel = negate(rel);
            const uint32_t w = writer[a];
            uint32_t wb = 0;
            for (uint32_t bb : body[h])
                if (w >= g.blocks[bb].first && w <= g.blocks[bb].last)
                    wb = bb;
            const int64_t step = step_of(d.insts[w], a);
            if (!step || !every_iteration(wb))
                continue;
            uint32_t bound = kb;
            const bool known = cmp->fmt == Fmt::SOPK || value_of(*cmp, b, bound);
            if (!known && !(b < 128 && writes[b] == 0))
                continue; // the bound: a constant, or a register the loop does not write
            bounded = terminates(rel, sgn, step, known, bound);
            if (!bounded && rel == r_ne && !known)
                bounded = ne_loop_bounded_by_entry(d, g, wave, h, in, a, b, step);
        }
        if (bounded)
            need[h] = 0;
    }
    return need;
}

} // namespace xlat
