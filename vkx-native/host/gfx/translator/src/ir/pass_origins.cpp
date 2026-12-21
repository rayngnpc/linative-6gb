// Unit P1: where each pointer and descriptor a memory instruction uses came from (design 5.2, 5.3, 5.12, 5.13).
//
// Today's register pass (src/emit/register_pass.cpp, origins.cpp, lower/smem.cpp, u1_salu.cpp, u6_buffer.cpp,
// emit/range_table.cpp, lower/u9_image.cpp) proves these facts on the corpus; here they are the same rules over SSA
// values. Each value gets an origin in a small lattice, joined where paths meet; each memory site is classified from
// the origins of its base, and the facts are written where the writers read them:
//
//   IrModule::mem_origins[site] for a scalar load (SLoad):
//     kind 3, code_table   both halves of the pointer come from s_getpc and sums with it: the program's own words.
//     kind 5, direct_host  a host-written 64-bit address (below): used as it is; IF_RangeDirect is set too.
//     kind 2, ubo_table    a table argument (or the sampler-heap dword) with high half zero at a constant offset that
//                          fits 5.12's blocks: the SLoad is rewritten to UboLoad(P[k]), imm = const_off | (block <<
//                          32), read from block arg_idx (0..2 the program's first three table arguments, 3 the sampler
//                          heap) at word ((P & 63, or 0 for the heap) + const_off) / 4; block_bytes holds each extent.
//     kind 1, root_arg     a table argument or heap dword (arg_cls, root dword arg_idx) with high half zero: the
//                          address is that heap's base + pointer + offset (const_off when the offset is constant).
//     absent               no single origin: the writer looks the address up (5.13) or refuses (5.2).
//   IF_RangeDirect on SBufferLoad, Buf*, and Global* (with an SGPR base) whose base is host-written (and BvhIntersect
//   only on compute-test-shell A_RAW pairs; AS SRVs in descriptor heaps carry 40-bit guest VAs translated via
//   RangeTable). IF_StorageSlot on an ImgLoad (not _mip) through a descriptor the program also stores or does an atomic
//   through. IrModule::atomic64_slots: each 64-bit image atomic's descriptor slot (root dword, byte offset) or one
//   dynamic.
//
// A host-written address (5.13: the host writes final addresses into the descriptor heaps and nowhere else): two
// adjacent words of one load through a table or heap pointer (a descriptor's base field), a raw pair of the compute
// test shell, or a root view's two dwords in order. A word of any other load (a buffer's data, a word through a final
// or unknown address) is the game's, and makes no final address. The geometry shell's driver record is final only
// where the shell made it readable (its safe word, record + 0xb8). In the builder's programs every address is looked
// up (its root table is verbatim), so they get no fact but the code-table one.
#include "pass_origins.h"
#include "known_bits.h"
#include "walk_memo.h"

#include <algorithm>
#include <bit>
#include <functional>
#include <map>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace xlat::ir {

namespace {

// NONE: not computed yet, the join's identity (the fixed point's start). A register no path wrote (Op::Undef) is
// anything: on the console it holds what the launch left there, so an address through it is not proven (22912's five
// table loads whose high half is zeroed only on one path go to 5.13's lookup, as the design says).
// A_HEAP: word `cls` of the load `c` through a table or heap pointer (c = 0: such a word, of one of several loads
// joined); A_LOAD: a word of any other scalar load (data). A_TABLEHI: the builder's root table's high half;
// A_REC / A_RECHI: the geometry shell's driver record (s8, s9).
enum AK : uint8_t {
    A_NONE,
    A_CONST,
    A_ARG,
    A_LOAD,
    A_HEAP,
    A_RAW,
    A_CODE,
    A_TABLEHI,
    A_REC,
    A_RECHI,
    A_SAMP_MIX,
    A_TOP
};

struct AV {
    uint8_t k = A_NONE, cls = 0, hi_or = 0;
    uint32_t c = 0; // the constant, the root dword, or the load
    bool operator==(const AV& o) const { return k == o.k && cls == o.cls && hi_or == o.hi_or && c == o.c; }
};

AV mk(uint8_t k, uint32_t c = 0, uint8_t cls = 0) {
    return {k, cls, 0, c};
}

bool samp_src(uint8_t k) {
    return k == A_CONST || k == A_LOAD || k == A_HEAP || k == A_RAW || k == A_SAMP_MIX;
}

bool is_view(const AV& a, ArgKind k) {
    return a.k == A_ARG && a.cls == uint8_t(k);
}

AV join(const AV& a, const AV& b) {
    if (a.k == A_NONE)
        return b;
    if (b.k == A_NONE || a == b)
        return a;
    if (a.k == A_HEAP && b.k == A_HEAP && a.cls == b.cls) // one word position of several heap loads
        return {A_HEAP, a.cls, uint8_t(a.hi_or | b.hi_or), a.c == b.c ? a.c : 0};
    if (is_view(a, ArgKind::view_hi) && is_view(b, ArgKind::view_hi) && a.c == b.c)
        return {A_ARG, a.cls, uint8_t(a.hi_or | b.hi_or), a.c};
    if (samp_src(a.k) && samp_src(b.k))
        return mk(A_SAMP_MIX);
    return mk(A_TOP);
}

// A 64-bit address from one host-written place: a descriptor's base field (two adjacent words of one heap load, or
// of the same word positions where several such loads were joined), a raw pair of the compute test shell, or a root
// view's two dwords in order. High-word bits-31:16-only edits (`hi_or == 1`) leave bits 47:0 of the address intact.
bool host_pair(const AV& lo, const AV& hi) {
    return (lo.k == A_RAW && hi.k == A_RAW) ||
           (!lo.hi_or && lo.k == A_HEAP && hi.k == A_HEAP && hi.cls == lo.cls + 1 && hi.c == lo.c) ||
           (!lo.hi_or && is_view(lo, ArgKind::view_lo) && is_view(hi, ArgKind::view_hi) && hi.c == lo.c + 1);
}
// Today's rule (lower/smem.cpp pair64, emit/range_table.cpp host_pair): any two loaded words (the census of O-3).
bool any_loaded_pair(const AV& lo, const AV& hi) {
    auto loaded = [](const AV& a) { return a.k == A_LOAD || a.k == A_HEAP || a.k == A_REC; };
    return loaded(lo) && loaded(hi);
}

struct Origins {
    IrModule& m;
    const PassOptions& opts;
    std::vector<AV> av;
    std::vector<ValueId> tablehi_ident; // IAnds that are the identity under the contract

    Origins(IrModule& m_, const PassOptions& o) : m(m_), opts(o) {}

    AV of(ValueId v) const { return v && v < av.size() ? av[v] : mk(A_TOP); }
    bool code(ValueId v) const { return of(v).k == A_CODE; }

    // Not computed yet: the result waits (the fixed point raises it later).
    bool waits(std::initializer_list<ValueId> vs) const {
        for (ValueId v : vs)
            if (of(v).k == A_NONE)
                return true;
        return false;
    }

    AV entry(const IrInst& i) const {
        switch (entry_kind(i.imm)) {
        case EntryKind::RootArg:
            return mk(A_ARG, entry_index(i.imm), uint8_t(entry_arg_kind(i.imm)));
        case EntryKind::ComputeTestSgpr:
        case EntryKind::ComputeTestVgpr:
            return mk(A_RAW);
        case EntryKind::DriverZero:
            return mk(A_CONST, 0);
        case EntryKind::GsDriverRecLo: // the geometry shell's driver record (shell_geometry.cpp, s8)
            return mk(A_REC);
        case EntryKind::GsDriverRecHi:
            return mk(A_RECHI);
        case EntryKind::RootTableAddrHi: // the builder's root table, below 2^40 (root_table.h)
            return mk(A_TABLEHI);
        default:
            return mk(A_TOP);
        }
    }

    // ReadLane(x, lane): a scalar spilled to a constant lane and read back from it (origins.cpp v_writelane), through
    // the spill's paths (a phi of WriteLane chains); a path that comes back to a phi being walked adds nothing, and a
    // phi's result is kept only when it met no phi still being walked but itself.
    AV read_lane(ValueId x, ValueId lane) const {
        uint32_t l = 0;
        if (!m.is_const32(lane, l))
            return mk(A_TOP);
        std::vector<ValueId> walking;
        std::map<ValueId, AV> done;
        size_t low = SIZE_MAX;
        const AV r = lane_of(x, l, walking, done, low);
        return r.k == A_NONE ? mk(A_TOP) : r;
    }
    AV lane_of(ValueId x, uint32_t l, std::vector<ValueId>& walking, std::map<ValueId, AV>& done, size_t& low) const {
        for (int depth = 0; depth < 256; depth++) {
            const IrInst& w = m.insts[x];
            if (w.op == Op::Copy) {
                x = w.args[0];
                continue;
            }
            if (w.op == Op::Phi) {
                if (const auto it = done.find(x); it != done.end())
                    return it->second;
                if (const auto at = std::find(walking.begin(), walking.end(), x); at != walking.end()) {
                    low = std::min(low, size_t(at - walking.begin()));
                    return mk(A_NONE);
                }
                if (walking.size() > 64)
                    return mk(A_TOP);
                const size_t pos = walking.size();
                walking.push_back(x);
                size_t inner = SIZE_MAX;
                AV r = mk(A_NONE);
                for (size_t k = 0; k < w.extra.size(); k += 2)
                    r = join(r, lane_of(w.extra[k], l, walking, done, inner));
                walking.pop_back();
                if (inner >= pos)
                    done[x] = r;
                else
                    low = std::min(low, inner);
                return r;
            }
            if (w.op != Op::WriteLane)
                return of(x);
            uint32_t wl = 0;
            if (!m.is_const32(w.args[2], wl))
                return mk(A_TOP);
            if (wl == l)
                return of(w.args[1]);
            x = w.args[0];
        }
        return mk(A_TOP);
    }

    // Dominators (Cooper, Harvey, Kennedy) over the blocks in reverse post-order.
    std::vector<BlockId> idom;
    void dominators() {
        const size_t nb = m.blocks.size();
        std::vector<int> order(nb, -1);
        for (size_t k = 0; k < m.rpo.size(); k++)
            order[m.rpo[k]] = int(k);
        idom.assign(nb, BlockId(~0u));
        if (m.rpo.empty())
            return;
        idom[m.rpo[0]] = m.rpo[0];
        auto meet = [&](BlockId a, BlockId b) {
            while (a != b) {
                while (order[a] > order[b])
                    a = idom[a];
                while (order[b] > order[a])
                    b = idom[b];
            }
            return a;
        };
        for (bool changed = true; changed;) {
            changed = false;
            for (size_t k = 1; k < m.rpo.size(); k++) {
                const BlockId b = m.rpo[k];
                BlockId d = BlockId(~0u);
                for (BlockId p : m.blocks[b].preds)
                    if (order[p] >= 0 && idom[p] != BlockId(~0u))
                        d = d == BlockId(~0u) ? p : meet(p, d);
                if (d != BlockId(~0u) && idom[b] != d) {
                    idom[b] = d;
                    changed = true;
                }
            }
        }
    }
    // A first-lane read of `mask` in block `b` reads an active lane: the mask is the launch's, or `b` is reached only
    // through an edge taken when some lane of the mask is set (s_cbranch_execz / execnz on it). Otherwise the mask may
    // be empty and the read gives lane 0's kept value.
    mutable std::unordered_map<uint64_t, uint8_t> some_lane_memo;
    bool some_lane(BlockId b, ValueId mask) const {
        const IrInst& mi = m.insts[mask];
        bool all = false;
        if (mi.op == Op::MaskEntry || (m.is_const_mask(mask, all) && all))
            return true;
        const uint64_t key = (uint64_t(b) << 32) | uint64_t(mask);
        if (const auto it = some_lane_memo.find(key); it != some_lane_memo.end())
            return it->second != 0;
        auto any_of_mask = [&](ValueId c) {
            const IrInst& ci = m.insts[c];
            return ci.op == Op::MaskAny && ci.args[0] == mask;
        };
        bool res = false;
        BlockId cur = b;
        for (int depth = 0; cur < idom.size() && idom[cur] != BlockId(~0u) && depth < 4096; depth++) {
            const IrBlock& B = m.blocks[cur];
            if (B.preds.size() == 1 && m.blocks[B.preds[0]].term) {
                const IrInst& t = m.insts[m.blocks[B.preds[0]].term];
                if (t.op == Op::CondBranch && cbranch_taken(t.imm) != cbranch_fall(t.imm)) {
                    const ValueId c = t.args[0];
                    if (any_of_mask(c) && cur == cbranch_taken(t.imm)) {
                        res = true;
                        break;
                    }
                    if (m.insts[c].op == Op::LNot && any_of_mask(m.insts[c].args[0]) && cur == cbranch_fall(t.imm)) {
                        res = true;
                        break;
                    }
                }
            }
            if (idom[cur] == cur)
                break;
            cur = idom[cur];
        }
        some_lane_memo[key] = res ? 1 : 0;
        return res;
    }

    AV transfer(ValueId id) {
        const IrInst& i = m.insts[id];
        const ValueId a0 = i.args[0], a1 = i.args[1];
        switch (i.op) {
        case Op::Const32:
            return mk(A_CONST, uint32_t(i.imm));
        case Op::Undef:
            return mk(A_TOP);
        case Op::Entry:
            return entry(i);
        case Op::Copy:
        case Op::Bitcast:
            return of(a0);
        case Op::ReadFirstLane: {
            // The first active lane of its mask holds what that mask's lanes hold, if there is one; under a mask that
            // may be empty the read is lane 0's kept value, joined in. A code origin stands either way: an s_getpc
            // address is read from the program's own words, bounded whatever it is (spv_mem.cpp load_code).
            const AV r = under(a0, a1);
            return some_lane(i.block, a1) || r.k == A_CODE ? r : join(r, of(a0));
        }
        case Op::Phi: {
            AV r = mk(A_NONE);
            for (size_t k = 0; k < i.extra.size(); k += 2)
                r = join(r, of(i.extra[k]));
            return r;
        }
        case Op::Select:
        case Op::LaneSelect:
            return join(of(i.args[1]), of(i.args[2]));
        case Op::WriteLane:
            return join(of(a0), of(a1));
        case Op::ReadLane:
            return read_lane(a0, a1);
        case Op::GetPc64:
            return mk(A_CODE);
        case Op::Lo32:
        case Op::Hi32:
            if (waits({a0}))
                return mk(A_NONE);
            return mk(code(a0) ? A_CODE : A_TOP);
        // The program counter and sums with it (origins.cpp): a carry or borrow into the high half keeps it one.
        case Op::IAdd:
            if (waits({a0, a1}))
                return mk(A_NONE);
            return mk(code(a0) || code(a1) ? A_CODE : A_TOP);
        case Op::ISub:
            if (waits({a0}))
                return mk(A_NONE);
            return mk(code(a0) ? A_CODE : A_TOP);
        case Op::Extract: {
            const IrInst& t = m.insts[a0];
            if (t.op == Op::UboLoad) // a table's or the sampler heap's words (an SLoad an earlier run placed)
                return mk(A_HEAP, a0, i.sub);
            if (t.op == Op::SLoad) { // through a table or heap pointer: the heaps' words; else data
                if (waits({t.args[0], t.args[1]}))
                    return mk(A_NONE);
                const AV lo = of(t.args[0]), hi = of(t.args[1]);
                const bool heap = lo.k == A_ARG && hi.k == A_CONST && hi.c == 0 &&
                                  (lo.cls == uint8_t(ArgKind::table) || lo.cls == uint8_t(ArgKind::res_heap) ||
                                   lo.cls == uint8_t(ArgKind::smp_heap));
                return heap ? mk(A_HEAP, a0, i.sub) : mk(A_LOAD);
            }
            if (t.op == Op::SBufferLoad) // a buffer's words: the game's data
                return mk(A_LOAD);
            if (i.sub != 0)
                return mk(A_TOP);
            if (t.op == Op::IAddCarry || t.op == Op::IAddCoCi) {
                if (waits({t.args[0], t.args[1]}))
                    return mk(A_NONE);
                return mk(code(t.args[0]) || code(t.args[1]) ? A_CODE : A_TOP);
            }
            if (t.op == Op::ISubBorrow || t.op == Op::ISubCoCi) {
                if (waits({t.args[0]}))
                    return mk(A_NONE);
                return mk(code(t.args[0]) ? A_CODE : A_TOP);
            }
            return mk(A_TOP);
        }
        // Fields ORed/set/masked above the 48-bit address of a root view's or heap descriptor's high half (VS_Clear's
        // stride, `s_bitset1_b32 s1, 16` in 507 mesh programs, descriptor stride/flag edits): bits 15:0 are unchanged.
        case Op::IOr: {
            if (waits({a0, a1}))
                return mk(A_NONE);
            for (int k = 0; k < 2; k++) {
                AV h = of(i.args[k]);
                const AV b = of(i.args[1 - k]);
                if ((is_view(h, ArgKind::view_hi) || h.k == A_HEAP) && b.k == A_CONST && (b.c & 0xffffu) == 0) {
                    h.hi_or = 1;
                    return h;
                }
            }
            return mk(A_TOP);
        }
        case Op::IBitset1:
        case Op::IBitset0: {
            if (waits({a0, a1}))
                return mk(A_NONE);
            AV h = of(a0);
            const AV b = of(a1);
            if ((is_view(h, ArgKind::view_hi) || h.k == A_HEAP) && b.k == A_CONST && (b.c & 31) >= 16) {
                h.hi_or = 1;
                return h;
            }
            return mk(A_TOP);
        }
        // The builder's `s_and_b32 s3, s1, 0xff`: the identity under the contract (its high half is below 2^40),
        // which keeps the translation right where a driver's addresses are above 2^40 (u1_salu.cpp).
        case Op::IAnd: {
            if (waits({a0, a1}))
                return mk(A_NONE);
            for (int k = 0; k < 2; k++) {
                const AV b = of(i.args[1 - k]);
                AV h = of(i.args[k]);
                if ((h.k == A_TABLEHI || h.k == A_RECHI) && b.k == A_CONST && (b.c & 0xffu) == 0xffu)
                    return h; // as an address's high half (the address is rebuilt from the whole half)
                if ((is_view(h, ArgKind::view_hi) || h.k == A_HEAP) && b.k == A_CONST && (b.c & 0xffffu) == 0xffffu) {
                    h.hi_or = 1;
                    return h;
                }
            }
            return mk(A_TOP);
        }
        case Op::IOr3: {
            const ValueId a2 = i.args[2];
            if (waits({a0, a1, a2}))
                return mk(A_NONE);
            for (int k = 0; k < 3; k++) {
                AV h = of(i.args[k]);
                if (!is_view(h, ArgKind::view_hi) && h.k != A_HEAP)
                    continue;
                const AV b = of(i.args[(k + 1) % 3]);
                const AV c = of(i.args[(k + 2) % 3]);
                if (b.k == A_CONST && (b.c & 0xffffu) == 0u && c.k == A_CONST && (c.c & 0xffffu) == 0u) {
                    h.hi_or = 1;
                    return h;
                }
            }
            return mk(A_TOP);
        }
        case Op::IAndOr: {
            const ValueId a2 = i.args[2];
            if (waits({a0, a1, a2}))
                return mk(A_NONE);
            const AV c = of(a2);
            if (c.k == A_CONST && (c.c & 0xffffu) == 0u) {
                for (int k = 0; k < 2; k++) {
                    AV h = of(i.args[k]);
                    const AV msk = of(i.args[1 - k]);
                    if ((is_view(h, ArgKind::view_hi) || h.k == A_HEAP) && msk.k == A_CONST &&
                        (msk.c & 0xffffu) == 0xffffu) {
                        h.hi_or = 1;
                        return h;
                    }
                }
            }
            return mk(A_TOP);
        }
        case Op::ILshlOr: {
            const ValueId a2 = i.args[2];
            if (waits({a1, a2}))
                return mk(A_NONE);
            AV h = of(a2);
            const AV sh = of(a1);
            if ((is_view(h, ArgKind::view_hi) || h.k == A_HEAP) && sh.k == A_CONST && (sh.c & 31u) >= 16u) {
                h.hi_or = 1;
                return h;
            }
            return mk(A_TOP);
        }
        default:
            return mk(A_TOP);
        }
    }

    void solve() {
        dominators();
        const size_t ni = m.insts.size();
        av.assign(ni, mk(A_NONE));
        for (ValueId v : m.entry_values)
            av[v] = transfer(v);

        // Round 0: full RPO pass (resolves acyclic values in one scan) while collecting non-local readers
        // (`ReadFirstLane`, `ReadLane`) that read through multi-hop chains.
        under_clear();
        std::vector<ValueId> rfls;
        std::vector<ValueId> work;
        std::vector<uint8_t> in_work(ni, 0);
        auto push_work = [&](ValueId u) {
            if (u && u < ni && !in_work[u] && av[u].k != A_TOP && !(m.insts[u].flags & IF_Dead)) {
                in_work[u] = 1;
                work.push_back(u);
            }
        };
        bool changed0 = false;
        auto visit0 = [&](ValueId v) {
            const IrInst& ins = m.insts[v];
            if ((ins.flags & IF_Dead) || av[v].k == A_TOP)
                return;
            if (ins.op == Op::ReadFirstLane || ins.op == Op::ReadLane)
                rfls.push_back(v);
            const AV r = transfer(v);
            if (!(r == av[v])) {
                av[v] = r;
                changed0 = true;
            }
        };
        for (BlockId b : m.rpo) {
            if (m.blocks[b].dead)
                continue;
            for (ValueId v : m.blocks[b].phis)
                visit0(v);
            for (ValueId v : m.blocks[b].body)
                visit0(v);
        }
        if (!changed0)
            return;

        // Build reverse dependency edges for non-A_TOP live instructions so subsequent rounds only touch values whose
        // inputs actually changed (monotonic lattice => identical least fixed point).
        std::vector<std::vector<ValueId>> users(ni);
        auto add_edge = [&](ValueId src, ValueId dst) {
            if (src && src < ni)
                users[src].push_back(dst);
        };
        auto index_inst = [&](ValueId v) {
            const IrInst& ins = m.insts[v];
            if ((ins.flags & IF_Dead) || av[v].k == A_TOP)
                return;
            switch (ins.op) {
            case Op::Copy:
            case Op::Bitcast:
            case Op::Lo32:
            case Op::Hi32:
            case Op::ISub:
                add_edge(ins.args[0], v);
                break;
            case Op::Select:
            case Op::LaneSelect:
                add_edge(ins.args[1], v);
                add_edge(ins.args[2], v);
                break;
            case Op::WriteLane:
            case Op::IAdd:
            case Op::IOr:
            case Op::IAnd:
            case Op::IBitset1:
            case Op::IBitset0:
                add_edge(ins.args[0], v);
                add_edge(ins.args[1], v);
                break;
            case Op::IOr3:
            case Op::IAndOr:
                add_edge(ins.args[0], v);
                add_edge(ins.args[1], v);
                add_edge(ins.args[2], v);
                break;
            case Op::ILshlOr:
                add_edge(ins.args[1], v);
                add_edge(ins.args[2], v);
                break;
            case Op::Phi:
                for (size_t k = 0; k < ins.extra.size(); k += 2)
                    add_edge(ins.extra[k], v);
                break;
            case Op::Extract: {
                const IrInst& t = m.insts[ins.args[0]];
                if (t.op == Op::SLoad || t.op == Op::IAddCarry || t.op == Op::IAddCoCi) {
                    add_edge(t.args[0], v);
                    add_edge(t.args[1], v);
                } else if (t.op == Op::ISubBorrow || t.op == Op::ISubCoCi) {
                    add_edge(t.args[0], v);
                }
                break;
            }
            default:
                break;
            }
        };
        for (BlockId b : m.rpo) {
            if (m.blocks[b].dead)
                continue;
            for (ValueId v : m.blocks[b].phis)
                index_inst(v);
            for (ValueId v : m.blocks[b].body)
                index_inst(v);
        }

        // Seed worklist with all live non-A_TOP Phis/body insts that still have a direct dependency (one scan), then
        // iterate worklist + non-local readers until fixed point.
        for (BlockId b : m.rpo) {
            if (m.blocks[b].dead)
                continue;
            for (ValueId v : m.blocks[b].phis)
                push_work(v);
            for (ValueId v : m.blocks[b].body) {
                const Op op = m.insts[v].op;
                if (op != Op::ReadFirstLane && op != Op::ReadLane && op != Op::Const32 && op != Op::Undef &&
                    op != Op::Entry && op != Op::GetPc64)
                    push_work(v);
            }
        }
        bool converged = false;
        for (int outer = 0; outer < 100000 && !converged; outer++) {
            bool any_change = false;
            size_t head = 0;
            while (head < work.size()) {
                const ValueId v = work[head++];
                in_work[v] = 0;
                if (av[v].k == A_TOP)
                    continue;
                const AV r = transfer(v);
                if (!(r == av[v])) {
                    av[v] = r;
                    any_change = true;
                    for (ValueId u : users[v])
                        push_work(u);
                }
            }
            work.clear();
            if (!rfls.empty()) {
                under_clear();
                for (ValueId v : rfls) {
                    if (av[v].k == A_TOP)
                        continue;
                    const AV r = transfer(v);
                    if (!(r == av[v])) {
                        av[v] = r;
                        any_change = true;
                        for (ValueId u : users[v])
                            push_work(u);
                    }
                }
            }
            converged = !any_change && work.empty();
        }
        under_clear();  // fresh memo for classify()'s under() queries against final av
        if (!converged) // the start is optimistic: what did not settle is not proven
            for (size_t v = 1; v < av.size(); v++)
                if (m.insts[v].block != 0 ||
                    std::find(m.entry_values.begin(), m.entry_values.end(), v) == m.entry_values.end())
                    av[v] = mk(A_TOP);
    }

    // A lane condition `a` that holds wherever `exec` does (`exec` an access's B1 exec operand, or the mask of a
    // first-lane read): the same value; a conjunction of conditions that each hold, or a disjunction with one that
    // does; the lane bit of the mask, or of either operand of a mask AND it is made of (the mask pass distributes lane
    // bits over mask algebra); or a condition that holds where one conjunct of a B1 exec does.
    mutable std::unordered_map<uint64_t, uint8_t> same_cond_memo; // 1 = exact false, 2 = true
    mutable std::vector<uint64_t> same_cond_visiting;
    // A walk the memo cannot keep (it met the cut-off, or leaned on a Phi pair being visited) is still the same walk
    // while what it reads is the same: the memo (no entry added since before the walk began), the visiting list, and
    // its depth. Such a walk is kept with the flags it raised and given again while that holds; a condition shared by
    // n conjunctions is otherwise walked along each of its 2^n paths. The answers are the walk's own.
    struct Rewalk {
        uint64_t memo_adds; // same_cond_memo's entries when the walk began (and ended)
        uint32_t visiting;  // the visiting list then: its newest entry's number
        bool res, lim, cyc;
    };
    struct RewalkKey {
        uint64_t pair; // (a, exec)
        uint32_t depth;
        bool operator==(const RewalkKey&) const = default;
    };
    struct RewalkKeyHash {
        size_t operator()(const RewalkKey& k) const {
            uint64_t h = (k.pair ^ (uint64_t(k.depth) << 40)) * 0x9e3779b97f4a7c15ull;
            return size_t(h ^ (h >> 29));
        }
    };
    mutable std::unordered_map<RewalkKey, Rewalk, RewalkKeyHash> same_cond_rewalk;
    mutable uint64_t same_cond_memo_adds = 0;
    mutable std::vector<uint32_t> same_cond_visiting_no; // beside same_cond_visiting
    mutable uint32_t same_cond_visits = 0;
    mutable uint32_t same_cond_steps = 0; // of the question being asked
    const bool remember = remember_walks();
    const uint32_t warm = walk_memo_warm_steps(); // nothing is remembered before this many steps
    const bool check = check_walks();             // tests: walk again what is given from memory
    mutable bool rewalk_plain = false;            // such a walk is in progress: nothing is given or kept
    const Rewalk* rewalk_find(const RewalkKey& k) const {
        if (!remember || rewalk_plain || ++same_cond_steps <= warm)
            return nullptr;
        const auto it = same_cond_rewalk.find(k);
        const uint32_t visiting = same_cond_visiting_no.empty() ? 0 : same_cond_visiting_no.back();
        return it != same_cond_rewalk.end() && it->second.memo_adds == same_cond_memo_adds &&
                       it->second.visiting == visiting
                   ? &it->second
                   : nullptr;
    }
    void rewalk_keep(const RewalkKey& k, uint64_t adds_before, bool res, bool lim, bool cyc) const {
        if (adds_before != same_cond_memo_adds || !remember || rewalk_plain || same_cond_steps <= warm)
            return;
        const uint32_t visiting = same_cond_visiting_no.empty() ? 0 : same_cond_visiting_no.back();
        same_cond_rewalk.insert_or_assign(k, Rewalk{adds_before, visiting, res, lim, cyc});
    }
    // Proves per-lane implication: for every lane l, exec[l] ==> a[l].
    // Supports unscalarized b1 <-> Mask mirrors (including co-inductive same-block Phi pairs and
    // contrapositive LNot/MaskAndN2), never caching stack-dependent cycle assumptions.
    bool same_cond_impl(ValueId a, ValueId exec, int depth, bool& hit_limit, bool& used_cycle) const {
        if (!a || !exec)
            return false;
        while (m.insts[a].op == Op::Copy && m.insts[a].args[0])
            a = m.insts[a].args[0];
        while (m.insts[exec].op == Op::Copy && m.insts[exec].args[0])
            exec = m.insts[exec].args[0];
        if (a == exec)
            return true;
        if (depth > 64) {
            hit_limit = true;
            return false;
        }
        const uint64_t key = (uint64_t(a) << 32) | uint64_t(exec);
        if (const auto it = same_cond_memo.find(key); it != same_cond_memo.end())
            return it->second == 2;
        if (std::find(same_cond_visiting.begin(), same_cond_visiting.end(), key) != same_cond_visiting.end()) {
            used_cycle = true;
            return true;
        }
        const RewalkKey walk_key{key, uint32_t(depth)};
        if (const Rewalk* w = rewalk_find(walk_key)) {
            if (check) {
                // The walk must answer the same, raise the same flags and add nothing to the memo.
                bool lim = false, cyc = false;
                rewalk_plain = true;
                const bool again = same_cond_impl(a, exec, depth, lim, cyc);
                rewalk_plain = false;
                g_walk_checks.origins++;
                g_walk_checks.wrong +=
                    again != w->res || lim != w->lim || cyc != w->cyc || w->memo_adds != same_cond_memo_adds;
            }
            hit_limit = hit_limit || w->lim;
            used_cycle = used_cycle || w->cyc;
            return w->res;
        }
        const uint64_t adds_before = same_cond_memo_adds;
        bool local_lim = false;
        bool local_cyc = false;
        auto rec = [&](ValueId na, ValueId ne) { return same_cond_impl(na, ne, depth + 1, local_lim, local_cyc); };
        // Proves per-lane `e ==> !bad` (disjointness of `e` and `bad`).
        auto implies_not = [&](auto&& self, ValueId bad, ValueId e, int d) -> bool {
            if (!bad || !e || d > 64) {
                if (d > 64)
                    local_lim = true;
                return false;
            }
            while (m.insts[e].op == Op::Copy && m.insts[e].args[0])
                e = m.insts[e].args[0];
            bool a1 = false;
            const IrInst& ei = m.insts[e];
            if ((ei.op == Op::ConstBool && ei.imm == 0) || (m.is_const_mask(e, a1) && !a1))
                return true;
            if (ei.op == Op::MaskLaneBit || ei.op == Op::MaskFromLane)
                return self(self, bad, ei.args[0], d + 1);
            if (ei.op == Op::LNot || ei.op == Op::MaskNot)
                return rec(ei.args[0], bad);
            if (ei.op == Op::MaskAndN2)
                return rec(ei.args[1], bad) || self(self, bad, ei.args[0], d + 1);
            if (ei.op == Op::LAnd || ei.op == Op::MaskAnd)
                return self(self, bad, ei.args[0], d + 1) || self(self, bad, ei.args[1], d + 1);
            if (ei.op == Op::LOr || ei.op == Op::MaskOr)
                return self(self, bad, ei.args[0], d + 1) && self(self, bad, ei.args[1], d + 1);
            return false;
        };
        const IrInst &x = m.insts[a], &y = m.insts[exec];
        bool res = false;
        bool all1 = false;
        if ((x.op == Op::ConstBool && x.imm != 0) || (m.is_const_mask(a, all1) && all1))
            res = true;
        else if ((y.op == Op::ConstBool && y.imm == 0) || (m.is_const_mask(exec, all1) && !all1))
            res = true;
        else if (x.op == Op::MaskLaneBit || x.op == Op::MaskFromLane)
            res = rec(x.args[0], exec);
        else if (y.op == Op::MaskLaneBit || y.op == Op::MaskFromLane)
            res = rec(a, y.args[0]);
        else if (x.op == Op::LAnd || x.op == Op::MaskAnd)
            res = rec(x.args[0], exec) && rec(x.args[1], exec);
        else if (x.op == Op::MaskAndN2)
            res = rec(x.args[0], exec) && implies_not(implies_not, x.args[1], exec, depth + 1);
        else if (x.op == Op::LNot || x.op == Op::MaskNot)
            res = implies_not(implies_not, x.args[0], exec, depth + 1);
        else if (y.op == Op::LOr || y.op == Op::MaskOr)
            res = rec(a, y.args[0]) && rec(a, y.args[1]);
        else {
            if (y.op == Op::LAnd || y.op == Op::MaskAnd)
                res = rec(a, y.args[0]) || rec(a, y.args[1]);
            else if (y.op == Op::MaskAndN2)
                res = rec(a, y.args[0]);
            if (!res && (x.op == Op::LOr || x.op == Op::MaskOr))
                res = rec(x.args[0], exec) || rec(x.args[1], exec);
            if (!res && x.op == Op::Phi && y.op == Op::Phi && x.block == y.block && !x.extra.empty() &&
                x.extra.size() == y.extra.size()) {
                bool same_preds = true;
                for (size_t k = 0; k + 1 < x.extra.size(); k += 2) {
                    if (x.extra[k + 1] != y.extra[k + 1]) {
                        same_preds = false;
                        break;
                    }
                }
                if (same_preds) {
                    same_cond_visiting.push_back(key);
                    same_cond_visiting_no.push_back(++same_cond_visits);
                    res = true;
                    for (size_t k = 0; k + 1 < x.extra.size(); k += 2) {
                        if (x.extra[k + 1] < m.blocks.size() && m.blocks[x.extra[k + 1]].dead)
                            continue;
                        if (!rec(x.extra[k], y.extra[k])) {
                            res = false;
                            break;
                        }
                    }
                    same_cond_visiting.pop_back();
                    same_cond_visiting_no.pop_back();
                }
            }
        }
        if (local_cyc)
            used_cycle = true;
        if (local_lim)
            hit_limit = true;
        if (!local_cyc) {
            if (res)
                same_cond_memo[key] = 2, same_cond_memo_adds++;
            else if (!local_lim)
                same_cond_memo[key] = 1, same_cond_memo_adds++;
        }
        rewalk_keep(walk_key, adds_before, res, local_lim, local_cyc);
        return res;
    }
    bool same_cond(ValueId a, ValueId exec) const {
        bool lim = false, cyc = false;
        same_cond_steps = 0;
        const bool res = same_cond_impl(a, exec, 0, lim, cyc);
        if (res && cyc && same_cond_visiting.empty())
            same_cond_memo[(uint64_t(a) << 32) | uint64_t(exec)] = 2, same_cond_memo_adds++;
        return res;
    }
    // A value's origin on the lanes where `exec` holds (an access's own exec operand): a lane select on that same
    // condition is its new value there (origins.cpp carried whole-register origins per exec frame for this). Sums
    // with the program counter are followed through such selects.
    // Memoised per (value, exec), each group of values that depend on one another (a loop) settled once, in the manner
    // of Tarjan's components: a value met again while its group is open contributes nothing yet; when the group's root
    // completes, the root's result is right, and so is every member's if all the group does is join and pass values on
    // (they reach the same inputs); otherwise a member takes its all-lanes origin `of`, which holds on every lane.
    using UKey = uint64_t;
    static UKey ukey(ValueId v, ValueId exec) { return (uint64_t(v) << 32) | uint64_t(exec); }
    struct FlatUnderMap {
        struct Entry {
            UKey key = 0;
            uint32_t gen = 0;
            AV val;
        };
        std::vector<Entry> tab;
        uint32_t gen = 1;
        size_t used = 0;

        static size_t mix(UKey k) {
            k ^= k >> 33;
            k *= 0xff51afd7ed558ccdULL;
            k ^= k >> 33;
            return size_t(k);
        }
        void clear() {
            used = 0;
            if (++gen == 0) {
                for (auto& e : tab)
                    e.gen = 0;
                gen = 1;
            }
        }
        void grow() {
            const size_t ncap = tab.empty() ? 256 : tab.size() * 2;
            std::vector<Entry> nt(ncap);
            const size_t mask = ncap - 1;
            for (const Entry& e : tab) {
                if (e.gen != gen)
                    continue;
                size_t idx = mix(e.key) & mask;
                while (nt[idx].gen == gen)
                    idx = (idx + 1) & mask;
                nt[idx] = e;
            }
            tab.swap(nt);
        }
        const AV* find(UKey k) const {
            if (tab.empty())
                return nullptr;
            const size_t mask = tab.size() - 1;
            size_t idx = mix(k) & mask;
            while (tab[idx].gen == gen) {
                if (tab[idx].key == k)
                    return &tab[idx].val;
                idx = (idx + 1) & mask;
            }
            return nullptr;
        }
        void put(UKey k, const AV& v) {
            if (tab.empty() || (used + 1) * 10 >= tab.size() * 7)
                grow();
            const size_t mask = tab.size() - 1;
            size_t idx = mix(k) & mask;
            while (tab[idx].gen == gen) {
                if (tab[idx].key == k) {
                    tab[idx].val = v;
                    return;
                }
                idx = (idx + 1) & mask;
            }
            tab[idx] = {k, gen, v};
            used++;
        }
    };
    mutable FlatUnderMap under_memo;
    mutable std::vector<UKey> under_stack;
    mutable size_t under_low = SIZE_MAX;
    mutable bool under_joins = true;
    void under_clear() const {
        under_memo.clear();
        under_stack.clear();
    }
    static bool joins_only(Op op) {
        return op == Op::Phi || op == Op::LaneSelect || op == Op::Copy || op == Op::Bitcast;
    }
    AV under(ValueId v, ValueId exec, int depth = 0) const {
        if (depth > 64)
            return of(v);
        const UKey key = ukey(v, exec);
        if (const AV* hit = under_memo.find(key))
            return *hit;
        for (size_t k = 0; k < under_stack.size(); k++) {
            if (under_stack[k] == key) {
                under_low = std::min(under_low, k);
                return mk(A_NONE);
            }
        }
        const size_t pos = under_stack.size();
        under_stack.push_back(key);
        const size_t saved_low = under_low;
        const bool saved_joins = under_joins;
        under_low = SIZE_MAX;
        under_joins = true;
        const AV r = under_eval(v, exec, depth);
        const bool joins = under_joins && joins_only(m.insts[v].op);
        if (under_low >= pos) { // the root of its group, or in none: settle the group
            for (size_t k = pos; k < under_stack.size(); k++) {
                const UKey mk_ = under_stack[k];
                under_memo.put(mk_, k == pos ? r : joins ? r : of(ValueId(mk_ >> 32)));
            }
            under_stack.resize(pos);
            under_low = saved_low;
            under_joins = saved_joins;
        } else { // open: its group is settled by its root
            under_low = std::min(saved_low, under_low);
            under_joins = saved_joins && joins;
        }
        return r;
    }
    AV under_eval(ValueId v, ValueId exec, int depth) const {
        const IrInst& i = m.insts[v];
        auto code_sum = [&](ValueId a, ValueId b) {
            return under(a, exec, depth + 1).k == A_CODE || (b && under(b, exec, depth + 1).k == A_CODE);
        };
        switch (i.op) {
        case Op::LaneSelect:
            if (same_cond(i.args[0], exec))
                return under(i.args[1], exec, depth + 1);
            return join(under(i.args[1], exec, depth + 1), under(i.args[2], exec, depth + 1));
        case Op::Copy:
        case Op::Bitcast:
            return under(i.args[0], exec, depth + 1);
        case Op::Phi: { // each path's value on the same lanes (the condition is one SSA value on every path)
            AV r = mk(A_NONE);
            for (size_t k = 0; k < i.extra.size(); k += 2)
                if (i.extra[k] != v)
                    r = join(r, under(i.extra[k], exec, depth + 1));
            return r;
        }
        case Op::IAdd:
            return code_sum(i.args[0], i.args[1]) ? mk(A_CODE) : of(v);
        case Op::ISub:
            return code_sum(i.args[0], 0) ? mk(A_CODE) : of(v);
        case Op::Extract: {
            const IrInst& t = m.insts[i.args[0]];
            if (i.sub == 0 && (t.op == Op::IAddCarry || t.op == Op::IAddCoCi) && code_sum(t.args[0], t.args[1]))
                return mk(A_CODE);
            if (i.sub == 0 && (t.op == Op::ISubBorrow || t.op == Op::ISubCoCi) && code_sum(t.args[0], 0))
                return mk(A_CODE);
            return of(v);
        }
        default:
            return of(v);
        }
    }

    // Which descriptor slot a T# word is (lower/u9_image.cpp, find_storage_slots): a word of a scalar load at a
    // constant offset through a root argument is its slot's (the argument, the high half and the byte offset), a word
    // of another scalar load at a constant offset its pointer's values', any other word only itself.
    using Key = std::tuple<int, uint64_t, uint64_t, uint32_t>;
    Key word_key(ValueId v) const {
        while (m.insts[v].op == Op::Copy)
            v = m.insts[v].args[0];
        const IrInst& d = m.insts[v];
        uint32_t off = 0;
        auto pack = [](const AV& a) { return uint64_t(a.k) << 48 | uint64_t(a.cls) << 40 | a.c; };
        if (d.op == Op::Extract && m.insts[d.args[0]].op == Op::SLoad) {
            const IrInst& s = m.insts[d.args[0]];
            if (m.is_const32(s.args[2], off)) {
                const AV lo = of(s.args[0]), hi = of(s.args[1]);
                if (lo.k == A_ARG && (hi.k == A_CONST || hi.k == A_ARG))
                    return {1, pack(lo), pack(hi), off + 4u * d.sub};
                return {2, s.args[0], s.args[1], off + 4u * d.sub};
            }
        }
        if (d.op == Op::Extract && m.insts[d.args[0]].op == Op::UboLoad) { // an SLoad this pass rewrote: its slot
            const IrInst& u = m.insts[d.args[0]];
            return {1, pack(of(u.args[0])), pack(mk(A_CONST, 0)), uint32_t(u.imm) + 4u * d.sub};
        }
        return {3, v, 0, 0};
    }
    // The slot of an image instruction's descriptor: its words in order from one slot, else none.
    bool desc_key(const IrInst& i, Key& out) const {
        const uint32_t ra = img_meta_naddr(i.imm), n = img_meta_nrsrc(i.imm);
        if (!n || i.extra.size() < ra + n)
            return false;
        const Key k0 = word_key(i.extra[ra]);
        if (std::get<0>(k0) == 3)
            return false;
        for (uint32_t w = 1; w < n; w++) {
            const Key kw = word_key(i.extra[ra + w]);
            if (std::get<0>(kw) != std::get<0>(k0) || std::get<1>(kw) != std::get<1>(k0) ||
                std::get<2>(kw) != std::get<2>(k0) || std::get<3>(kw) != std::get<3>(k0) + 4u * w)
                return false;
        }
        out = k0;
        return true;
    }

    uint32_t classify(std::string* stats);
};

// Conservative non-code address proof for GlobalLoad/SLoad in `uses_getpc` shaders (`Input::non_code_global_load`):
// proves that a 64-bit address's high 32-bit half `hi_v` cannot target `[kPcBase, kPcBase + code_span)` (where
// bits 47:32 of `kPcBase = 0x7f0000000000` are `0x7f00`, and low-word carries/offsets shift `hi_v` by at most
// `[-1, +2]` mod 2^16, so only `(hi_v & 0xffff) in {0x7efe, 0x7eff, 0x7f00, 0x7f01}` can ever reach code words).
// Two independent, sound proofs (either succeeding proves non-code):
//   1. Bit-range disjointness (`HiRange::disjoint_from_pc`): tracks known zero/one bits and unsigned `[umin, umax]`
//      of `hi_v` under active-lane `exec` and dominating `CondBranch` predicates (peeling `LaneSelect` on proven
//      active predicates, handling `Hi32(IShl64(Pack64(x, 0), sh))` and `IAdd`/`IAddCarry`/`IAddCoCi`, returning
//      conservative TOP on any non-trivial cycle).
//   2. Non-code SSA provenance (`Prov::NonCode`): after checking whether any `GetPc64`-derived value can escape into
//      memory (`pc_escapes_mem`) or LDS (`pc_escapes_lds`), proves `hi_v` derives exclusively from host pointers or
//      non-escaping memory/LDS loads plus safe non-`kPcBase` offsets, with zero `GetPc64`, `Undef`, raw test inputs,
//      or `kPcBase`-range constants anywhere in its active-lane backward SSA slice.
class NonCodeAnalyzer {
  public:
    using ImpliesFn = std::function<bool(ValueId, ValueId)>;

    NonCodeAnalyzer(const IrModule& m_, const std::vector<BlockId>* idom_, ImpliesFn implies_fn_)
        : m(m_), idom(idom_), implies_fn(std::move(implies_fn_)) {
        analyze_pc_escape();
    }

    bool is_non_code(BlockId blk, ValueId hi_v, ValueId exec) const {
        if (!hi_v || hi_v >= m.insts.size())
            return false;
        std::vector<ValueId> dom_preds;
        collect_dom_preds(blk, dom_preds);
        // Proof 1: pure bit-range disjointness of (hi_v & 0xffff) from {0x7efe..0x7f01}.
        {
            std::vector<ValueId> visiting;
            std::unordered_map<uint64_t, HiRange> memo;
            bool hit_cyc = false;
            const HiRange hr = eval_hi_range(hi_v, exec, dom_preds, visiting, memo, 0, hit_cyc);
            if (hr.disjoint_from_pc())
                return true;
        }
        // Proof 2: backward SSA provenance anchored in host pointers / non-escaping memory or LDS loads.
        {
            std::vector<uint64_t> visiting;
            std::unordered_map<uint64_t, uint8_t> memo;
            bool hit_cyc = false;
            const Prov p = eval_prov(hi_v, exec, dom_preds, visiting, memo, 0, hit_cyc);
            if (p == P_NON_CODE)
                return true;
        }
        return false;
    }

  private:
    enum Prov : uint8_t { P_NONE = 0, P_SAFE_CONST = 1, P_NON_CODE = 2, P_MAY_CODE = 3 };

    struct HiRange {
        KnownBits32 kb;
        uint32_t umin = 0;
        uint32_t umax = 0xffffffffu;

        static HiRange top() { return {KnownBits32::unknown(), 0u, 0xffffffffu}; }
        static HiRange constant(uint32_t v) { return {KnownBits32::constant(v), v, v}; }

        void tighten() {
            if (kb.conflict()) {
                *this = top();
                return;
            }
            umin = std::max(umin, kb.one);
            umax = std::min(umax, ~kb.zero);
            if (umin > umax) {
                *this = top();
                return;
            }
            if (umin == umax) {
                kb = KnownBits32::constant(umin);
            } else if (umax < 0xffffffffu) {
                const uint32_t lz = umax ? uint32_t(std::countl_zero(umax)) : 32u;
                kb.zero |= lz >= 32u ? ~0u : (~0u << (32u - lz));
            }
        }

        static HiRange join(const HiRange& a, const HiRange& b) {
            HiRange r{KnownBits32::join(a.kb, b.kb), std::min(a.umin, b.umin), std::max(a.umax, b.umax)};
            r.tighten();
            return r;
        }

        // True iff (x & 0xffff) cannot lie in {0x7efe, 0x7eff, 0x7f00, 0x7f01}.
        bool disjoint_from_pc() const {
            if (kb.conflict())
                return false;
            if ((kb.one & 0x8000u) != 0u)
                return true;
            if ((kb.zero & 0x7e00u) != 0u)
                return true;
            if (umax < 0x7efeu)
                return true;
            if (umin > 0x7f01u && umax <= 0xffffu)
                return true;
            return false;
        }
    };

    const IrModule& m;
    const std::vector<BlockId>* idom = nullptr;
    ImpliesFn implies_fn;
    std::vector<uint8_t> pc_tainted;
    bool pc_escapes_mem = false;
    bool pc_escapes_lds = false;

    static bool is_const_near_pc(uint32_t c) {
        const uint32_t lo16 = c & 0xffffu;
        return lo16 >= 0x7efeu && lo16 <= 0x7f01u;
    }

    ValueId strip_copy(ValueId v) const {
        for (int d = 0; d < 16 && v && v < m.insts.size(); d++) {
            const Op op = m.insts[v].op;
            if (op == Op::Copy && m.insts[v].args[0]) {
                v = m.insts[v].args[0];
                continue;
            }
            if (op == Op::Bitcast && m.insts[v].args[0] && m.insts[v].args[0] < m.insts.size() &&
                (m.insts[v].ty == Ty::U32 || m.insts[v].ty == Ty::F32) &&
                (m.insts[m.insts[v].args[0]].ty == Ty::U32 || m.insts[m.insts[v].args[0]].ty == Ty::F32)) {
                v = m.insts[v].args[0];
                continue;
            }
            break;
        }
        return v;
    }

    bool implies_local(ValueId a, ValueId e, int depth = 0) const {
        if (!a || !e || depth > 24)
            return false;
        a = strip_copy(a);
        e = strip_copy(e);
        if (a == e)
            return true;
        if (implies_fn)
            return implies_fn(a, e);
        if (a >= m.insts.size() || e >= m.insts.size())
            return false;
        const IrInst& ai = m.insts[a];
        const IrInst& ei = m.insts[e];
        if ((ei.op == Op::LAnd || ei.op == Op::MaskAnd) &&
            (implies_local(a, ei.args[0], depth + 1) || implies_local(a, ei.args[1], depth + 1)))
            return true;
        if (ei.op == Op::MaskAndN2 && implies_local(a, ei.args[0], depth + 1))
            return true;
        if ((ei.op == Op::MaskLaneBit || ei.op == Op::MaskFromLane) && implies_local(a, ei.args[0], depth + 1))
            return true;
        if ((ai.op == Op::MaskLaneBit || ai.op == Op::MaskFromLane) && implies_local(ai.args[0], e, depth + 1))
            return true;
        if ((ai.op == Op::LOr || ai.op == Op::MaskOr) &&
            (implies_local(ai.args[0], e, depth + 1) || implies_local(ai.args[1], e, depth + 1)))
            return true;
        if ((ai.op == Op::LAnd || ai.op == Op::MaskAnd) && implies_local(ai.args[0], e, depth + 1) &&
            implies_local(ai.args[1], e, depth + 1))
            return true;
        return false;
    }

    bool cond_holds(ValueId cond, ValueId exec, const std::vector<ValueId>& dom_preds) const {
        if (!cond)
            return false;
        if (exec && implies_local(cond, exec))
            return true;
        for (ValueId dp : dom_preds)
            if (implies_local(cond, dp))
                return true;
        return false;
    }

    void collect_dom_preds(BlockId blk, std::vector<ValueId>& out) const {
        if (!idom || blk >= idom->size() || blk >= m.blocks.size())
            return;
        BlockId cur = blk;
        for (size_t step = 0; step < m.blocks.size() && cur < idom->size() && (*idom)[cur] != BlockId(~0u); step++) {
            const IrBlock& B = m.blocks[cur];
            if (B.preds.size() == 1) {
                const BlockId p = B.preds[0];
                if (p < m.blocks.size() && m.blocks[p].term) {
                    const IrInst& t = m.insts[m.blocks[p].term];
                    if (t.op == Op::CondBranch && cbranch_taken(t.imm) != cbranch_fall(t.imm)) {
                        const ValueId c = t.args[0];
                        if (cur == cbranch_taken(t.imm)) {
                            out.push_back(c);
                        } else if (cur == cbranch_fall(t.imm) && c < m.insts.size() && m.insts[c].op == Op::LNot) {
                            out.push_back(m.insts[c].args[0]);
                        }
                    }
                }
            }
            if ((*idom)[cur] == cur)
                break;
            cur = (*idom)[cur];
        }
    }

    static bool is_load_like(Op op) {
        switch (op) {
        case Op::SLoad:
        case Op::UboLoad:
        case Op::SBufferLoad:
        case Op::BufLoad:
        case Op::BufLoadFmt:
        case Op::GlobalLoad:
        case Op::ImgLoad:
        case Op::ImgSample:
        case Op::ImgGetResinfo:
        case Op::LdsRead:
        case Op::BvhIntersect:
            return true;
        default:
            return false;
        }
    }

    void analyze_pc_escape() {
        const size_t ni = m.insts.size();
        pc_tainted.assign(ni, 0);
        std::vector<ValueId> wl;
        std::vector<std::vector<ValueId>> users(ni);
        auto add_edge = [&](ValueId src, ValueId dst) {
            if (src && src < ni)
                users[src].push_back(dst);
        };
        for (size_t v = 1; v < ni; v++) {
            const IrInst& ins = m.insts[v];
            if (ins.flags & IF_Dead)
                continue;
            if (ins.op == Op::GetPc64) {
                pc_tainted[v] = 1;
                wl.push_back(ValueId(v));
                continue;
            }
            if (is_load_like(ins.op) || ins.op == Op::ICmp || ins.op == Op::ICmp16 || ins.op == Op::FCmp ||
                ins.op == Op::F16Cmp || ins.op == Op::FClass || ins.op == Op::MaskFromLane || ins.op == Op::MaskAny ||
                ins.op == Op::MaskLaneBit || ins.op == Op::MaskEq || ins.op == Op::MaskNe)
                continue;
            if (ins.op == Op::Select || ins.op == Op::LaneSelect) {
                add_edge(ins.args[1], ValueId(v));
                add_edge(ins.args[2], ValueId(v));
            } else if (ins.op == Op::ReadFirstLane || ins.op == Op::ReadLane) {
                add_edge(ins.args[0], ValueId(v));
            } else if (ins.op == Op::WriteLane) {
                add_edge(ins.args[0], ValueId(v));
                add_edge(ins.args[1], ValueId(v));
            } else if (ins.op == Op::Extract) {
                const ValueId src = ins.args[0];
                if (src && src < ni) {
                    const Op sop = m.insts[src].op;
                    const bool is_carry =
                        (sop == Op::IAddCarry || sop == Op::IAddCoCi || sop == Op::ISubBorrow || sop == Op::ISubCoCi) &&
                        ins.sub != 0;
                    if (!is_load_like(sop) && !is_carry)
                        add_edge(src, ValueId(v));
                }
            } else if (ins.op == Op::Phi) {
                for (size_t k = 0; k + 1 < ins.extra.size(); k += 2)
                    add_edge(ins.extra[k], ValueId(v));
            } else {
                for (ValueId a : ins.args)
                    add_edge(a, ValueId(v));
                for (ValueId a : ins.extra)
                    add_edge(a, ValueId(v));
            }
        }
        for (size_t head = 0; head < wl.size(); head++) {
            const ValueId u = wl[head];
            for (ValueId dst : users[u]) {
                if (!pc_tainted[dst]) {
                    pc_tainted[dst] = 1;
                    wl.push_back(dst);
                }
            }
        }
        auto any_tainted = [&](ValueId a) { return a && a < ni && pc_tainted[a] != 0; };
        for (size_t v = 1; v < ni; v++) {
            const IrInst& ins = m.insts[v];
            if (ins.flags & IF_Dead)
                continue;
            switch (ins.op) {
            case Op::GlobalStore:
            case Op::GlobalAtomic:
                for (size_t k = 1; k < ins.extra.size(); k++)
                    if (any_tainted(ins.extra[k]))
                        pc_escapes_mem = true;
                break;
            case Op::BufStore:
            case Op::BufStoreFmt:
            case Op::BufAtomic:
                for (size_t k = 4; k < ins.extra.size(); k++)
                    if (any_tainted(ins.extra[k]))
                        pc_escapes_mem = true;
                break;
            case Op::ImgStore:
            case Op::ImgAtomic:
                for (ValueId a : ins.args)
                    if (any_tainted(a))
                        pc_escapes_mem = true;
                for (ValueId a : ins.extra)
                    if (any_tainted(a))
                        pc_escapes_mem = true;
                break;
            case Op::LdsWrite:
                if (any_tainted(ins.args[1]) || any_tainted(ins.args[2]))
                    pc_escapes_lds = true;
                for (ValueId a : ins.extra)
                    if (any_tainted(a))
                        pc_escapes_lds = true;
                break;
            case Op::LdsAtomic:
                if (any_tainted(ins.args[1]) || any_tainted(ins.args[2]))
                    pc_escapes_lds = true;
                break;
            default:
                break;
            }
        }
    }

    HiRange eval_hi_range(ValueId v, ValueId exec, const std::vector<ValueId>& dom_preds,
                          std::vector<ValueId>& visiting, std::unordered_map<uint64_t, HiRange>& memo, int depth,
                          bool& hit_cyc) const {
        v = strip_copy(v);
        if (!v || v >= m.insts.size() || depth > 24)
            return HiRange::top();
        const uint64_t key = (uint64_t(v) << 32) | uint64_t(exec);
        if (const auto it = memo.find(key); it != memo.end())
            return it->second;
        if (std::find(visiting.begin(), visiting.end(), v) != visiting.end()) {
            hit_cyc = true;
            return HiRange::top();
        }
        visiting.push_back(v);
        bool local_cyc = false;
        auto rec = [&](ValueId a, ValueId e) {
            return eval_hi_range(a, e, dom_preds, visiting, memo, depth + 1, local_cyc);
        };
        const IrInst& ins = m.insts[v];
        HiRange r = HiRange::top();
        switch (ins.op) {
        case Op::Const32:
            r = HiRange::constant(uint32_t(ins.imm));
            break;
        case Op::Entry: {
            const EntryKind ek = entry_kind(ins.imm);
            if (ek == EntryKind::DriverZero ||
                (!m.compute_shell && m.stage == Stage::pixel && ek == EntryKind::PrimMask)) {
                r = HiRange::constant(0u);
            } else if (!m.compute_shell && ek == EntryKind::RootArg &&
                       ArgKind(entry_arg_kind(ins.imm)) == ArgKind::view_hi) {
                r = {KnownBits32{0xffff0000u, 0u}, 0u, 0xffffu};
            }
            break;
        }
        case Op::LaneSelect:
            if (cond_holds(ins.args[0], exec, dom_preds))
                r = rec(ins.args[1], exec);
            else
                r = HiRange::join(rec(ins.args[1], exec), rec(ins.args[2], exec));
            break;
        case Op::Select:
            r = HiRange::join(rec(ins.args[1], exec), rec(ins.args[2], exec));
            break;
        case Op::Phi:
            if (!ins.extra.empty()) {
                bool any = false;
                for (size_t k = 0; k + 1 < ins.extra.size(); k += 2) {
                    const ValueId inc = strip_copy(ins.extra[k]);
                    if (inc == v)
                        continue;
                    const HiRange ir = rec(inc, exec);
                    r = any ? HiRange::join(r, ir) : ir;
                    any = true;
                    if (r.kb.zero == 0 && r.kb.one == 0 && r.umin == 0 && r.umax == 0xffffffffu)
                        break;
                }
                if (!any)
                    r = HiRange::top();
            }
            break;
        case Op::ReadFirstLane:
        case Op::ReadLane: {
            static const std::vector<ValueId> kEmptyPreds;
            std::unordered_map<uint64_t, HiRange> xlane_memo;
            r = eval_hi_range(ins.args[0], 0, kEmptyPreds, visiting, xlane_memo, depth + 1, local_cyc);
            break;
        }
        case Op::WriteLane: {
            static const std::vector<ValueId> kEmptyPreds;
            std::unordered_map<uint64_t, HiRange> xlane_memo;
            r = HiRange::join(eval_hi_range(ins.args[0], 0, kEmptyPreds, visiting, xlane_memo, depth + 1, local_cyc),
                              eval_hi_range(ins.args[1], 0, kEmptyPreds, visiting, xlane_memo, depth + 1, local_cyc));
            break;
        }
        case Op::IAnd: {
            const HiRange a = rec(ins.args[0], exec), b = rec(ins.args[1], exec);
            r = {KnownBits32::bit_and(a.kb, b.kb), 0u, std::min(a.umax, b.umax)};
            r.tighten();
            break;
        }
        case Op::IOr: {
            const HiRange a = rec(ins.args[0], exec), b = rec(ins.args[1], exec);
            r = {KnownBits32::bit_or(a.kb, b.kb), std::max(a.umin, b.umin), 0xffffffffu};
            r.tighten();
            break;
        }
        case Op::IOr3: {
            const HiRange a = rec(ins.args[0], exec), b = rec(ins.args[1], exec), c = rec(ins.args[2], exec);
            r = {KnownBits32::bit_or(KnownBits32::bit_or(a.kb, b.kb), c.kb), std::max({a.umin, b.umin, c.umin}),
                 0xffffffffu};
            r.tighten();
            break;
        }
        case Op::IAndOr: {
            const HiRange a = rec(ins.args[0], exec), b = rec(ins.args[1], exec), c = rec(ins.args[2], exec);
            r = {KnownBits32::bit_or(KnownBits32::bit_and(a.kb, b.kb), c.kb), c.umin, 0xffffffffu};
            r.tighten();
            break;
        }
        case Op::IXor: {
            const HiRange a = rec(ins.args[0], exec), b = rec(ins.args[1], exec);
            r = {KnownBits32::bit_xor(a.kb, b.kb), 0u, 0xffffffffu};
            r.tighten();
            break;
        }
        case Op::INot: {
            const HiRange a = rec(ins.args[0], exec);
            r = {KnownBits32::bit_not(a.kb), 0u, 0xffffffffu};
            r.tighten();
            break;
        }
        case Op::IBitset0: {
            uint32_t bit = 0;
            if (m.is_const32(ins.args[1], bit)) {
                const HiRange a = rec(ins.args[0], exec);
                r = {KnownBits32::bitset0(a.kb, bit), 0u, a.umax};
                r.tighten();
            }
            break;
        }
        case Op::IBitset1: {
            uint32_t bit = 0;
            if (m.is_const32(ins.args[1], bit)) {
                const HiRange a = rec(ins.args[0], exec);
                r = {KnownBits32::bitset1(a.kb, bit), a.umin, 0xffffffffu};
                r.tighten();
            }
            break;
        }
        case Op::IShl: {
            uint32_t sh = 0;
            if (m.is_const32(ins.args[1], sh)) {
                const HiRange a = rec(ins.args[0], exec);
                r = {KnownBits32::shl_const(a.kb, sh), 0u, 0xffffffffu};
                r.tighten();
            }
            break;
        }
        case Op::ILShr: {
            uint32_t sh = 0;
            if (m.is_const32(ins.args[1], sh)) {
                const HiRange a = rec(ins.args[0], exec);
                const uint32_t s = sh & 31u;
                r = {KnownBits32::lshr_const(a.kb, s), a.umin >> s, a.umax >> s};
                r.tighten();
            }
            break;
        }
        case Op::IBfeU: {
            uint32_t off = 0, w = 0;
            if (m.is_const32(ins.args[1], off) && m.is_const32(ins.args[2], w)) {
                const HiRange a = rec(ins.args[0], exec);
                r = {KnownBits32::bfe_const(a.kb, off, w, false), 0u, 0xffffffffu};
                r.tighten();
            }
            break;
        }
        case Op::Hi32: {
            const ValueId src = strip_copy(ins.args[0]);
            if (src && src < m.insts.size()) {
                const IrInst& si = m.insts[src];
                if (si.op == Op::Pack64) {
                    r = rec(si.args[1], exec);
                } else if (si.op == Op::IShl64) {
                    const ValueId p = strip_copy(si.args[0]);
                    if (p && p < m.insts.size() && m.insts[p].op == Op::Pack64) {
                        const HiRange hi_in = rec(m.insts[p].args[1], exec);
                        if (hi_in.umax == 0) {
                            const HiRange sh = rec(si.args[1], exec);
                            if (sh.umax < 32u) {
                                const uint32_t mx = sh.umax == 0 ? 0u : ((1u << sh.umax) - 1u);
                                r = {KnownBits32{~mx, 0u}, 0u, mx};
                                r.tighten();
                            }
                        }
                    }
                }
            }
            break;
        }
        case Op::IAdd: {
            const HiRange a = rec(ins.args[0], exec), b = rec(ins.args[1], exec);
            const uint64_t smax = uint64_t(a.umax) + uint64_t(b.umax);
            const uint32_t umin = smax <= 0xffffffffull ? (a.umin + b.umin) : 0u;
            const uint32_t umax = smax <= 0xffffffffull ? uint32_t(smax) : 0xffffffffu;
            r = {KnownBits32::add(a.kb, b.kb), umin, umax};
            r.tighten();
            break;
        }
        case Op::Extract: {
            const ValueId src = ins.args[0];
            if (src && src < m.insts.size() && ins.sub == 0) {
                const IrInst& si = m.insts[src];
                if (si.op == Op::IAddCarry || si.op == Op::IAddCoCi) {
                    const HiRange a = rec(si.args[0], exec), b = rec(si.args[1], exec);
                    const uint64_t cmax = si.op == Op::IAddCoCi ? 1ull : 0ull;
                    const uint64_t smax = uint64_t(a.umax) + uint64_t(b.umax) + cmax;
                    const uint32_t umin = smax <= 0xffffffffull ? (a.umin + b.umin) : 0u;
                    const uint32_t umax = smax <= 0xffffffffull ? uint32_t(smax) : 0xffffffffu;
                    const KnownBits32 kb = si.op == Op::IAddCarry
                                               ? KnownBits32::add(a.kb, b.kb)
                                               : KnownBits32::join(KnownBits32::add_carry(a.kb, b.kb, 0u),
                                                                   KnownBits32::add_carry(a.kb, b.kb, 1u));
                    r = {kb, umin, umax};
                    r.tighten();
                }
            }
            break;
        }
        default:
            break;
        }
        if ((m.passes_run & Pass_Uniformity) && ins.ty == Ty::U32 && ins.umin <= ins.umax) {
            r.umin = std::max(r.umin, ins.umin);
            r.umax = std::min(r.umax, ins.umax);
            r.tighten();
        }
        visiting.pop_back();
        if (local_cyc)
            hit_cyc = true;
        else
            memo.emplace(key, r);
        return r;
    }

    static Prov join_prov(Prov a, Prov b) {
        if (a == P_NONE)
            return b;
        if (b == P_NONE)
            return a;
        if (a == P_MAY_CODE || b == P_MAY_CODE)
            return P_MAY_CODE;
        if (a == P_NON_CODE || b == P_NON_CODE)
            return P_NON_CODE;
        return P_SAFE_CONST;
    }

    Prov eval_prov(ValueId v, ValueId exec, const std::vector<ValueId>& dom_preds, std::vector<uint64_t>& visiting,
                   std::unordered_map<uint64_t, uint8_t>& memo, int depth, bool& hit_cyc) const {
        v = strip_copy(v);
        if (!v || v >= m.insts.size() || depth > 32)
            return P_MAY_CODE;
        const uint64_t key = (uint64_t(v) << 32) | uint64_t(exec);
        if (const auto it = memo.find(key); it != memo.end())
            return Prov(it->second);
        if (std::find(visiting.begin(), visiting.end(), key) != visiting.end()) {
            hit_cyc = true;
            return P_NONE;
        }
        visiting.push_back(key);
        bool local_cyc = false;
        auto rec = [&](ValueId a, ValueId e) {
            return eval_prov(a, e, dom_preds, visiting, memo, depth + 1, local_cyc);
        };
        const IrInst& ins = m.insts[v];
        Prov r = P_MAY_CODE;
        switch (ins.op) {
        case Op::GetPc64:
        case Op::Undef:
            r = P_MAY_CODE;
            break;
        case Op::Const32:
            r = is_const_near_pc(uint32_t(ins.imm)) ? P_MAY_CODE : P_SAFE_CONST;
            break;
        case Op::Const64:
            r = is_const_near_pc(uint32_t(ins.imm >> 32)) ? P_MAY_CODE : P_SAFE_CONST;
            break;
        case Op::Entry: {
            const EntryKind ek = entry_kind(ins.imm);
            if (ek == EntryKind::DriverZero || ek == EntryKind::GroupId || ek == EntryKind::ThreadId ||
                ek == EntryKind::LaneId || ek == EntryKind::WaveId || ek == EntryKind::MeshGroupId ||
                ek == EntryKind::VertexId || ek == EntryKind::InstanceId || ek == EntryKind::PrimMask ||
                ek == EntryKind::GsDriverRecLo || ek == EntryKind::GsDriverRecHi || ek == EntryKind::RootTableAddrLo ||
                ek == EntryKind::RootTableAddrHi) {
                r = P_NON_CODE;
            } else if (!m.compute_shell && ek == EntryKind::RootArg) {
                const ArgKind ak = ArgKind(entry_arg_kind(ins.imm));
                if (ak == ArgKind::table || ak == ArgKind::res_heap || ak == ArgKind::smp_heap ||
                    ak == ArgKind::view_lo || ak == ArgKind::view_hi)
                    r = P_NON_CODE;
            }
            break;
        }
        case Op::LaneSelect:
            if (cond_holds(ins.args[0], exec, dom_preds)) {
                r = rec(ins.args[1], exec);
            } else {
                const Prov pt = rec(ins.args[1], exec);
                r = pt == P_MAY_CODE ? P_MAY_CODE : join_prov(pt, rec(ins.args[2], exec));
            }
            break;
        case Op::Select: {
            const Prov pt = rec(ins.args[1], exec);
            r = pt == P_MAY_CODE ? P_MAY_CODE : join_prov(pt, rec(ins.args[2], exec));
            break;
        }
        case Op::Phi:
            if (!ins.extra.empty()) {
                Prov acc = P_NONE;
                for (size_t k = 0; k + 1 < ins.extra.size(); k += 2) {
                    const ValueId inc = strip_copy(ins.extra[k]);
                    if (inc == v)
                        continue;
                    acc = join_prov(acc, rec(inc, exec));
                    if (acc == P_MAY_CODE)
                        break;
                }
                r = acc == P_NONE ? P_MAY_CODE : acc;
            }
            break;
        case Op::ReadFirstLane:
        case Op::ReadLane: {
            static const std::vector<ValueId> kEmptyPreds;
            std::unordered_map<uint64_t, uint8_t> xlane_memo;
            r = eval_prov(ins.args[0], 0, kEmptyPreds, visiting, xlane_memo, depth + 1, local_cyc);
            break;
        }
        case Op::WriteLane: {
            static const std::vector<ValueId> kEmptyPreds;
            std::unordered_map<uint64_t, uint8_t> xlane_memo;
            const Prov p0 = eval_prov(ins.args[0], 0, kEmptyPreds, visiting, xlane_memo, depth + 1, local_cyc);
            r = p0 == P_MAY_CODE
                    ? P_MAY_CODE
                    : join_prov(p0, eval_prov(ins.args[1], 0, kEmptyPreds, visiting, xlane_memo, depth + 1, local_cyc));
            break;
        }
        case Op::Extract: {
            const ValueId src = ins.args[0];
            if (src && src < m.insts.size()) {
                const IrInst& si = m.insts[src];
                switch (si.op) {
                case Op::UboLoad:
                    r = pc_escapes_mem ? P_MAY_CODE : P_NON_CODE;
                    break;
                case Op::SBufferLoad:
                case Op::BufLoad:
                case Op::BufLoadFmt:
                case Op::ImgLoad:
                case Op::ImgSample:
                case Op::ImgGetResinfo:
                case Op::BvhIntersect:
                    r = pc_escapes_mem ? P_MAY_CODE : P_NON_CODE;
                    break;
                case Op::LdsRead:
                    r = pc_escapes_lds ? P_MAY_CODE : P_NON_CODE;
                    break;
                case Op::SLoad:
                case Op::GlobalLoad: {
                    const auto it = m.mem_origins.find(src);
                    const bool is_code_origin = it != m.mem_origins.end() && it->second.kind == 3;
                    const bool src_addr_pc = (si.op == Op::SLoad) ? (pc_tainted[si.args[0]] || pc_tainted[si.args[1]])
                                                                  : (pc_tainted[si.args[0]] || pc_tainted[si.args[1]] ||
                                                                     pc_tainted[si.args[2]] || pc_tainted[si.args[3]]);
                    r = (!pc_escapes_mem && !is_code_origin && !src_addr_pc) ? P_NON_CODE : P_MAY_CODE;
                    break;
                }
                case Op::IAddCarry:
                case Op::IAddCoCi:
                case Op::ISubBorrow:
                case Op::ISubCoCi:
                    if (ins.sub != 0) {
                        r = P_SAFE_CONST;
                    } else {
                        const Prov p0 = rec(si.args[0], exec);
                        r = p0 == P_MAY_CODE ? P_MAY_CODE : join_prov(p0, rec(si.args[1], exec));
                    }
                    break;
                default:
                    break;
                }
            }
            break;
        }
        case Op::Hi32: {
            const ValueId src = strip_copy(ins.args[0]);
            if (src && src < m.insts.size()) {
                const IrInst& si = m.insts[src];
                if (si.op == Op::Pack64) {
                    r = rec(si.args[1], exec);
                } else if (si.op == Op::IShl64 || si.op == Op::ILShr64) {
                    const Prov p0 = rec(si.args[0], exec);
                    r = p0 == P_MAY_CODE ? P_MAY_CODE : join_prov(p0, rec(si.args[1], exec));
                }
            }
            break;
        }
        case Op::Lo32:
            r = rec(ins.args[0], exec);
            break;
        case Op::Pack64:
        case Op::IAdd:
        case Op::ISub:
        case Op::IAnd:
        case Op::IOr:
        case Op::IXor:
        case Op::IAndN2:
        case Op::IOrN2:
        case Op::IShl:
        case Op::ILShr:
        case Op::IAShr:
        case Op::IBitset0:
        case Op::IBitset1:
        case Op::IMul: {
            const Prov p0 = rec(ins.args[0], exec);
            r = p0 == P_MAY_CODE ? P_MAY_CODE : join_prov(p0, rec(ins.args[1], exec));
            break;
        }
        case Op::IOr3:
        case Op::IAndOr:
        case Op::ILshlAdd:
        case Op::IAddLshl:
        case Op::ILshlOr:
        case Op::IBfeU:
        case Op::IBfeS: {
            Prov acc = P_NONE;
            for (int k = 0; k < 3; k++) {
                acc = join_prov(acc, rec(ins.args[k], exec));
                if (acc == P_MAY_CODE)
                    break;
            }
            r = acc == P_NONE ? P_MAY_CODE : acc;
            break;
        }
        case Op::INot:
            r = rec(ins.args[0], exec);
            break;
        default:
            break;
        }
        // Any non-Const32/Const64/Pack64 op returning P_SAFE_CONST (e.g. INot, ILshlAdd, IBfeU, Lo32, Hi32,
        // 2-op/3-op arithmetic) could synthesize a kPcBase-range constant (0x7efe..0x7f01); verify disjointness.
        if (r == P_SAFE_CONST && ins.op != Op::Const32 && ins.op != Op::Const64 && ins.op != Op::Pack64 &&
            ins.op != Op::Copy && ins.op != Op::Bitcast && ins.op != Op::LaneSelect && ins.op != Op::Phi &&
            !(ins.op == Op::Extract && ins.sub != 0)) {
            std::vector<ValueId> rvis;
            std::unordered_map<uint64_t, HiRange> rmemo;
            bool rcyc = false;
            if (!eval_hi_range(v, exec, dom_preds, rvis, rmemo, 0, rcyc).disjoint_from_pc())
                r = P_MAY_CODE;
        }
        visiting.pop_back();
        if (local_cyc)
            hit_cyc = true;
        else
            memo.emplace(key, uint8_t(r));
        return r;
    }
};

uint32_t Origins::classify(std::string* stats) {
    std::map<std::string, uint32_t> census;
    auto count = [&](const std::string& k) {
        if (stats)
            census[k]++;
    };
    uint32_t found = 0;
    bool any_unknown_addr = false;
    auto set = [&](ValueId id, const MemOrigin& o) {
        m.mem_origins[id] = o;
        found++;
    };
    auto direct = [&](ValueId id) {
        m.insts[id].flags |= IF_RangeDirect;
        MemOrigin o;
        o.kind = 5;
        set(id, o);
    };
    std::vector<std::pair<ValueId, uint64_t>> to_block; // SLoads read from a uniform block: (site, UboLoad imm)
    std::vector<std::pair<ValueId, Key>> loads;
    std::vector<Key> written;
    std::vector<ValueId> non_code_candidates; // GlobalLoad/SLoad sites to test in uses_getpc shaders
    if (m.uses_getpc) {
        for (size_t v = 1; v < m.insts.size(); v++)
            m.insts[v].flags &= ~IF_NonCodeAddr;
    }
    for (BlockId b : m.rpo) {
        if (m.blocks[b].dead)
            continue;
        for (ValueId id : m.blocks[b].body) {
            const IrInst& i = m.insts[id];
            if (i.flags & IF_Dead)
                continue;
            switch (i.op) {
            case Op::SLoad: {
                const AV lo = of(i.args[0]), hi = of(i.args[1]);
                uint32_t off = 0;
                const bool off_k = m.is_const32(i.args[2], off);
                MemOrigin o;
                if (lo.k == A_CODE && hi.k == A_CODE) {
                    o.kind = 3; // the program's own words, wherever its arithmetic took it (5.2)
                    set(id, o);
                    count("sload_code");
                } else if (m.builder) {
                    any_unknown_addr = true;
                    count("sload_builder"); // the root table is verbatim: looked up (5.13)
                } else if (lo.k == A_REC || hi.k == A_RECHI) {
                    // The geometry shell's driver record points at its safe word, less 0xb8: only that word is
                    // readable (shell_geometry.cpp), and only its own two halves address it.
                    if (lo.k == A_REC && hi.k == A_RECHI && off_k && off >= 0xb8 && off + 4u * i.sub <= 0xc0) {
                        direct(id);
                        count("sload_record");
                    } else {
                        any_unknown_addr = true;
                        count("sload_record_other");
                    }
                } else if (host_pair(lo, hi)) {
                    direct(id);
                    count("sload_direct");
                } else if (!(hi.k == A_CONST && hi.c == 0)) {
                    any_unknown_addr = true;
                    if (any_loaded_pair(lo, hi))
                        count("lost_sload");
                    if (m.uses_getpc)
                        non_code_candidates.push_back(id);
                    count("sload_unknown64");
                } else if (lo.k == A_ARG &&
                           (lo.cls == uint8_t(ArgKind::table) || lo.cls == uint8_t(ArgKind::res_heap) ||
                            lo.cls == uint8_t(ArgKind::smp_heap))) {
                    o.kind = 1;
                    o.arg_cls = lo.cls;
                    o.arg_idx = uint16_t(lo.c);
                    o.const_off = off_k ? off : 0;
                    // 5.12 (register_pass.cpp table_block): a table argument among the program's first three, or the
                    // sampler-heap dword, at a constant offset whose end fits a block; never the resource-heap dword.
                    const uint32_t bytes = off + 4u * i.sub;
                    if (opts.table_blocks && off_k && !i.args[3] && !(i.flags & (IF_Glc | IF_Dlc)) && bytes >= off &&
                        bytes <= 65536 - 64 && lo.cls != uint8_t(ArgKind::res_heap)) {
                        uint32_t blk = 3;
                        if (lo.cls == uint8_t(ArgKind::table)) {
                            blk = 0;
                            for (uint32_t k = 0; k < lo.c && k < m.rs.dwords.size(); k++)
                                blk += m.rs.dwords[k] == ArgKind::table;
                        }
                        if (lo.cls == uint8_t(ArgKind::table) && blk >= 3)
                            count("sload_table4"); // a table past the third: no block, its heap's base + pointer
                        else {
                            o.kind = 2;
                            o.arg_idx = uint16_t(blk);
                            m.block_bytes[blk] = std::max(m.block_bytes[blk], bytes);
                            to_block.push_back({id, uint64_t(off) | uint64_t(blk) << 32});
                        }
                    }
                    set(id, o);
                    count(std::string("sload_") + (o.kind == 2 ? "block_" : "base_") + arg_kind_name(ArgKind(lo.cls)));
                } else {
                    any_unknown_addr = true;
                    count("sload_unknown32");
                }
                break;
            }
            case Op::UboLoad: { // rewritten by an earlier run: its block's extent and origin again
                const uint32_t blk = uint32_t(i.imm >> 32) & 3u, off = uint32_t(i.imm);
                m.block_bytes[blk] = std::max(m.block_bytes[blk], off + 4u * i.sub);
                MemOrigin o;
                o.kind = 2;
                o.arg_cls = of(i.args[0]).cls;
                o.arg_idx = uint16_t(blk);
                o.const_off = off;
                set(id, o);
                count("sload_block_again");
                break;
            }
            case Op::SBufferLoad:
                if (!m.builder && host_pair(of(i.args[0]), of(i.args[1]))) {
                    direct(id);
                    count("sbuf_direct");
                } else {
                    any_unknown_addr = true;
                    count("sbuf_unknown");
                    if (any_loaded_pair(of(i.args[0]), of(i.args[1])))
                        count("lost_sbuf");
                }
                break;
            case Op::BufLoad:
            case Op::BufStore:
            case Op::BufLoadFmt:
            case Op::BufStoreFmt:
            case Op::BufAtomic:
                if (!m.builder && host_pair(of(i.args[0]), of(i.args[1]))) {
                    direct(id);
                    count("buf_direct");
                } else {
                    any_unknown_addr = true;
                    count("buf_unknown");
                    if (any_loaded_pair(of(i.args[0]), of(i.args[1])))
                        count("lost_buf");
                }
                if ((i.op == Op::BufLoadFmt || i.op == Op::BufStoreFmt) && !buf_tbuf_format(i.imm)) {
                    uint32_t w3 = 0;
                    count(m.is_const32(i.args[3], w3) ? "fmt_const" : "fmt_dynamic");
                }
                break;
            case Op::GlobalLoad:
            case Op::GlobalStore:
            case Op::GlobalAtomic: { // a per-lane address with no SGPR base is looked up unless it is code
                const bool sbase = (i.flags & IF_HasSAddr) != 0;
                const ValueId exec = i.extra.empty() ? 0 : i.extra[0];
                const AV lo = under(i.args[sbase ? 2 : 0], exec), hi = under(i.args[sbase ? 3 : 1], exec);
                if (lo.k == A_CODE && hi.k == A_CODE) {
                    MemOrigin o;
                    o.kind = 3;
                    set(id, o);
                    count("global_code");
                } else if (!m.builder && sbase && host_pair(lo, hi)) {
                    direct(id);
                    if (m.uses_getpc && i.op == Op::GlobalLoad)
                        non_code_candidates.push_back(id);
                    count("global_direct");
                } else {
                    any_unknown_addr = true;
                    count(sbase ? "global_unknown_sbase" : "global_unknown_vaddr");
                    if (m.uses_getpc && i.op == Op::GlobalLoad)
                        non_code_candidates.push_back(id);
                    if (sbase && any_loaded_pair(lo, hi))
                        count("lost_global");
                }
                break;
            }
            case Op::BvhIntersect: {
                // Acceleration-structure SRVs in descriptor heaps carry 40-bit guest VAs (not device BDAs) so native RT
                // (RtTlasTable keyed by guest VA) and SW BVH (RangeTable lookup) share one descriptor encoding. Never
                // mark A_HEAP pairs IF_RangeDirect; only compute-test-shell A_RAW pairs hold final addresses.
                const uint32_t ra = img_meta_naddr(i.imm);
                if (!m.builder && i.extra.size() >= ra + 2) {
                    const AV lo = of(i.extra[ra]), hi = of(i.extra[ra + 1]);
                    if (lo.k == A_RAW && hi.k == A_RAW) {
                        direct(id);
                        count("bvh_direct");
                    } else {
                        any_unknown_addr = true;
                        count("bvh_unknown");
                        if (any_loaded_pair(lo, hi))
                            count("lost_bvh");
                    }
                } else {
                    any_unknown_addr = true;
                    count("bvh_unknown");
                }
                break;
            }
            case Op::ImgLoad: {
                Key k;
                if (i.sub == 0 && desc_key(i, k))
                    loads.push_back({id, k});
                break;
            }
            case Op::ImgStore:
            case Op::ImgAtomic: {
                Key k;
                const bool known = desc_key(i, k);
                if (known)
                    written.push_back(k);
                if (i.op == Op::ImgAtomic && AtomicOp(i.sub) == AtomicOp::UMax && img_meta_dmask(i.imm) == 0x3) {
                    Atomic64Slot s;
                    if (known && std::get<0>(k) == 1) {
                        s.root_param = uint32_t(std::get<1>(k) & 0xffffffffu);
                        s.byte_offset = std::get<3>(k);
                    } else {
                        s.dynamic = true;
                    }
                    const bool have =
                        std::any_of(m.atomic64_slots.begin(), m.atomic64_slots.end(), [&](const Atomic64Slot& a) {
                            return a.dynamic == s.dynamic && a.root_param == s.root_param &&
                                   a.byte_offset == s.byte_offset;
                        });
                    if (!have)
                        m.atomic64_slots.push_back(s);
                    count(s.dynamic ? "atomic64_dynamic" : "atomic64_slot");
                }
                break;
            }
            default:
                break;
            }
        }
    }
    std::sort(written.begin(), written.end());
    for (const auto& [id, k] : loads)
        if (std::binary_search(written.begin(), written.end(), k)) {
            m.insts[id].flags |= IF_StorageSlot;
            count("storage_slot");
        }
    // 5.12: a block-eligible scalar load becomes UboLoad(P[k]) reading block `imm >> 32` at byte `imm & 0xffffffff`
    // (plus P[k] & 63 for a table's block; the sampler heap's block 3 starts at the heap).
    for (const auto& [id, imm] : to_block) {
        IrInst& i = m.insts[id];
        i.op = Op::UboLoad;
        i.args[1] = i.args[2] = 0;
        i.imm = imm;
    }
    if (!non_code_candidates.empty()) {
        NonCodeAnalyzer nca(m, &idom, [this](ValueId a, ValueId e) { return same_cond(a, e); });
        for (ValueId id : non_code_candidates) {
            const IrInst& i = m.insts[id];
            const bool is_gl = i.op == Op::GlobalLoad;
            const ValueId hi_v = is_gl ? ((i.flags & IF_HasSAddr) ? i.args[3] : i.args[1]) : i.args[1];
            const ValueId exec = is_gl ? (i.extra.empty() ? 0 : i.extra[0]) : i.args[3];
            if (nca.is_non_code(i.block, hi_v, exec)) {
                m.insts[id].flags |= IF_NonCodeAddr;
                count(is_gl ? "global_non_code" : "sload_non_code");
            }
        }
    }
    m.all_addresses_from_descriptors = !m.builder && !m.compute_shell && !any_unknown_addr;
    if (std::count(m.rs.dwords.begin(), m.rs.dwords.end(), ArgKind::table) >= 4)
        count("program_tables4"); // a program with a fourth table argument (its loads get no block)
    if (stats)
        for (const auto& [name, c] : census)
            *stats += " org:" + name + "=" + std::to_string(c);
    return found;
}

} // namespace

uint32_t find_origins(IrModule& m, const PassOptions& opts, std::string* stats) {
    Origins o(m, opts);
    o.solve();
    // `s_and_b32 sN, <high half>, 0xff` becomes a copy of the half (pass_fold then folds the copy): for the builder's
    // root table everywhere (the identity under the contract: the table lies below 2^40); for the geometry shell's
    // driver record only where every user is a scalar load's high half (the address is rebuilt from the whole half;
    // as a value, an SCC say, the half is not its low byte).
    std::vector<uint8_t> other_use(m.insts.size(), 0);
    auto use = [&](ValueId v, bool as_load_hi) {
        if (v && v < other_use.size() && !as_load_hi)
            other_use[v] = 1;
    };
    for (size_t v = 1; v < m.insts.size(); v++) {
        const IrInst& i = m.insts[v];
        if (i.flags & IF_Dead)
            continue;
        for (int k = 0; k < 4; k++)
            use(i.args[k], i.op == Op::SLoad && k == 1);
        const size_t step = i.op == Op::Phi ? 2 : 1;
        for (size_t k = 0; k < i.extra.size(); k += step)
            use(i.extra[k], false);
    }
    for (const ShellReturnState& sr : m.shell_returns) {
        use(sr.exec, false);
        use(sr.scc, false);
        for (const auto& [r, v] : sr.regs)
            use(v, false);
    }
    for (const LockstepRegion& r : m.regions)
        use(r.live_var, false);
    for (size_t v = 1; v < m.insts.size(); v++) {
        IrInst& i = m.insts[v];
        if (i.op != Op::IAnd || (i.flags & IF_Dead) || i.ty != Ty::U32)
            continue;
        const uint8_t kind = o.av[v].k;
        if (kind != A_TABLEHI && !(kind == A_RECHI && !other_use[v]))
            continue;
        const int k = o.of(i.args[0]).k == kind ? 0 : 1;
        i.op = Op::Copy;
        i.args[0] = i.args[k];
        i.args[1] = 0;
        i.flags |= IF_TableHiIdent;
    }
    m.passes_run |= Pass_Origins;
    m.mem_origins.clear();
    m.atomic64_slots.clear();
    m.block_bytes[0] = m.block_bytes[1] = m.block_bytes[2] = m.block_bytes[3] = 0;
    return o.classify(stats);
}

bool prove_non_code_addr_standalone(const IrModule& m, const IrInst& ins) {
    if (!m.uses_getpc || (ins.op != Op::GlobalLoad && ins.op != Op::SLoad))
        return false;
    const bool is_gl = ins.op == Op::GlobalLoad;
    const ValueId hi_v = is_gl ? ((ins.flags & IF_HasSAddr) ? ins.args[3] : ins.args[1]) : ins.args[1];
    const ValueId exec = is_gl ? (ins.extra.empty() ? 0 : ins.extra[0]) : ins.args[3];
    NonCodeAnalyzer nca(m, nullptr, {});
    return nca.is_non_code(ins.block, hi_v, exec);
}

} // namespace xlat::ir
