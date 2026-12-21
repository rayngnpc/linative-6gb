// Shared internal types and LdsPass declaration for pass_lds.cpp and pass_lds_eval.cpp.
#pragma once

#include "ir_pred.h"
#include "pass.h"

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xlat::ir::lds_detail {

constexpr uint32_t kMaxThreads = 1024; // a compute group's limit; a larger one is not modelled (every address unknown)
constexpr int kMaxDepth = 64;          // address expressions are short; a deeper one is unknown
constexpr uint32_t kMaxRounds = 64;
constexpr uint32_t kMaxValues = 1024; // a bounded shared value tried value by value at most this high    // barrier
                                      // placement rounds before every remaining hazard is given its own

// An address: shared * mult + table[thread], modulo 2^32 (H2). known == false: anything.
struct LaneVal {
    bool known = false;
    ValueId shared = 0; // the shared term's value (0: none)
    uint8_t align = 0;  // trailing zero bits known in shared * mult, at most 2
    uint32_t tab = 0;   // index of the per-thread table
    uint32_t mult = 1;  // the constant the shared value is multiplied by
    bool operator==(const LaneVal& o) const {
        return known == o.known && shared == o.shared && tab == o.tab &&
               (!known || (align == o.align && mult == o.mult));
    }
};

inline int nargs_of(const IrInst& ins) {
    int n = 0;
    while (n < 4 && ins.args[n])
        n++;
    return n;
}

// The host's bytes of an access of w bytes at byte address a (spv_lds_io.cpp): (dword, byte mask) pairs.
inline int footprint(uint32_t a, uint32_t w, uint32_t dw[2], uint8_t mk[2]) {
    dw[0] = a >> 2;
    mk[0] = w == 2 ? ((a & 2) ? 0xc : 0x3) : 0xf; // any width but 2 and 8 (none is lifted) as its whole dword
    if (w != 8)
        return 1;
    dw[1] = (a + 4) >> 2;
    mk[1] = 0xf;
    return 2;
}

struct BoundedLoop {
    BlockId hdr = ~0u;
    BlockId pre = ~0u;
    BlockId latch = ~0u;
    BlockId exit_blk = ~0u;
    std::vector<uint8_t> in_loop; // size nb
    std::vector<BlockId> blocks;  // loop blocks in m.rpo order
    uint32_t iters = 0;           // 1..17 (for header_tested, includes final header exit iteration)
    bool header_tested = false;   // true: hdr runs 0..iters-1, body blocks (b != hdr) run 0..iters-2
    std::vector<std::unordered_map<ValueId, uint32_t>> phi_u32;
    std::vector<std::unordered_map<ValueId, uint32_t>> phi_b1;
    std::vector<std::unordered_map<ValueId, uint32_t>> phi_mask;
};

struct Site {
    ValueId id = 0;
    BlockId b = 0;
    uint32_t at = 0; // its index in the block's body
    uint32_t pc = 0;
    uint8_t kind = 0; // 1 read, 2 write, 3 atomic
    bool rtn = false;
    AtomicOp aop = AtomicOp::Add;
    uint32_t off = 0, w = 4;
    LaneVal v;
    uint32_t active = ~0u; // table of the threads that may make it (0/1), ~0u: every thread
    // H7: value-independent address facts (hold across all lanes, waves, and loop iterations):
    uint32_t k0 = 0, k1 = 0, align_mask = 0; // exact known bits of (addr + off) mod 2^32 & dword-invariant mask
    bool has_f_range = false;
    uint64_t f_lo = 0, f_hi = 0;           // fold [umin..umax] dword-aligned byte range [f_lo, f_hi)
    uint32_t stride_k = 0, stride_rem = 0; // no-wrap (addr + off) >> 2 == (stride_k/4)*X + stride_rem
    uint32_t lane_priv_mod = 0,
             lane_priv_off = 0; // H7d: ((addr+off)>>2) % mod == (thread + off) % mod (mod pow2 >= threads)
    // H8: bounded per-thread induction loop per-iteration addresses & active masks
    int32_t loop_idx = -1;
    std::vector<LaneVal> iter_addrs;
    std::vector<uint32_t> iter_acts;       // may-active (upper bound via lanes_of, for hazards/bounds)
    std::vector<uint32_t> iter_exact_acts; // exact active (via lanes_where, for compute_lds_zero)
    // Non-loop uniform constant-set Phi (e.g., tessellation shift phi {2,3,4}) feeding address/mask.
    ValueId const_phi = 0;
};

// Exact known-0 / known-1 bits of (a + b) mod 2^32 from known bits (a0, a1) and (b0, b1).

void add_known_bits(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1, uint32_t& out0, uint32_t& out1);
void add_const_known(uint32_t a0, uint32_t a1, uint32_t c, uint32_t& out0, uint32_t& out1);
void compute_known_bits(const IrModule& m, std::vector<uint32_t>& out_k0, std::vector<uint32_t>& out_k1);
bool always_disjoint(const Site& p, const Site& q);
bool commutative(AtomicOp op);
bool conflict(const Site& p, const Site& q);

class LdsPass {
  public:
    LdsPass(IrModule& m, const Cfg& g, const PassOptions& opts) : m(m), g(g), opts(opts) {}
    void run(PassStats* st);

  private:
    IrModule& m;
    const Cfg& g;
    const PassOptions& opts;
    uint32_t W = 64, threads = 0;
    std::vector<std::vector<uint32_t>> tabs;
    std::unordered_map<uint64_t, std::vector<uint32_t>> tab_by_hash;
    // Values are evaluated in the lanes an access is made in: ctx is that access's exec (a B1; 0: every lane).
    ValueId ctx = 0;
    std::unordered_map<uint64_t, std::pair<uint8_t, LaneVal>> memo; // (ctx, value) -> (1 in progress / 2 done, value)
    // H6: a shared value taken as one constant (subst = its id), evaluated apart (memo_subst, cleared per value)
    ValueId subst = 0;
    uint32_t subst_val = 0;
    std::unordered_map<uint64_t, std::pair<uint8_t, LaneVal>> memo_subst;
    // H8: bounded per-thread induction loops
    std::vector<BoundedLoop> bounded_loops;
    std::vector<int32_t> blk_loop;
    const std::unordered_map<ValueId, uint32_t>* loop_u32_subst = nullptr;
    const std::unordered_map<ValueId, uint32_t>* loop_b1_subst = nullptr;
    const std::unordered_map<ValueId, uint32_t>* loop_mask_subst = nullptr;
    std::vector<uint8_t> is_entry;
    std::vector<uint32_t> kb0_all;
    std::vector<Site> sites;
    // per block, in body order: (body index, site index, or kBarrierEvent for a barrier); what a walk scans
    static constexpr uint32_t kBarrierEvent = ~0u;
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> events;
    std::vector<uint32_t> event_pos; // per site: index inside events[site.b]
    std::vector<uint32_t> interesting_idx;
    std::vector<BlockId> interesting_blks;
    std::vector<uint8_t> synced;       // per site: IF_LdsSync* before this site
    std::vector<uint8_t> synced_after; // per site: pass-inserted LDS Op::Barrier immediately after this site
    // a pair's verdict, keyed on every field it is computed from (the second reading's L2-2: not a hash of them)
    struct PairKeyHash {
        size_t operator()(const std::array<uint64_t, 6>& a) const noexcept {
            uint64_t h = 1469598103934665603ull;
            for (uint64_t x : a) {
                x ^= x >> 33;
                x *= 0xff51afd7ed558ccdull;
                h ^= x;
                h *= 1099511628211ull;
            }
            return size_t(h);
        }
    };
    std::unordered_map<std::array<uint64_t, 6>, bool, PairKeyHash> pair_memo;
    struct H6KeyHash {
        size_t operator()(const std::array<uint32_t, 4>& a) const noexcept {
            uint64_t h = (uint64_t(a[0]) << 32) | a[1];
            uint64_t k = (uint64_t(a[2]) << 32) | a[3];
            h ^= k * 0x9e3779b97f4a7c15ull;
            h ^= h >> 33;
            return size_t(h * 0xff51afd7ed558ccdull);
        }
    };
    std::unordered_map<std::array<uint32_t, 4>, bool, H6KeyHash> h6_memo;
    // Cached (tlo, thi) over threads for a given (tab, active) pair so range_of() is O(1).
    std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>> tab_minmax_memo;
    // Direct flat cache for disjoint(sites[pi], sites[qi]) across rounds (0=unknown, 1=disjoint, 2=not disjoint).
    std::vector<uint8_t> site_disjoint;
    size_t site_disjoint_n = 0;
    // Scratch buffer reused across disjoint() calls.
    struct Touch {
        uint32_t dw;
        uint8_t mask, lane, side;
    };
    std::vector<Touch> touch_scratch;

    uint32_t intern(std::vector<uint32_t> t);
    LaneVal table(std::vector<uint32_t> t) { return {true, 0, 0, intern(std::move(t))}; }
    LaneVal shared_term(ValueId id, int depth);
    uint8_t align_of(ValueId id, int depth);
    LaneVal eval(ValueId id, int depth = 0);
    LaneVal compute(ValueId id, int depth);
    bool within(ValueId inner, ValueId outer, int depth = 0) const;
    bool ballot_within(ValueId b, ValueId outer, int depth) const;
    mutable std::vector<ValueId> assumed; // Phis taken within outer while their back values are checked
    bool holds(ValueId cond) const { return cond && implies(ctx, cond); }
    bool implies(ValueId a, ValueId c, int depth = 0) const;
    bool contradicts(ValueId a, ValueId c, int depth = 0) const;
    LaneVal address(const IrInst& ins, bool active_lanes);
    uint32_t mask_where(ValueId mk, int depth = 0);
    uint32_t lanes_where(ValueId cond, int depth = 0);
    uint32_t lanes_may(ValueId cond, int depth = 0);
    uint32_t lanes_of(const IrInst& ins);
    void detect_bounded_loops();
    bool disjoint_bounded_loop(const Site& p, const Site& q);
    bool check_colliding_writes();
    bool disjoint(const Site& p, const Site& q);
    bool phi_bound(ValueId u, uint32_t& hi) const;
    bool const_phi_values(ValueId u, std::vector<uint32_t>& vals) const;
    ValueId find_const_phi(ValueId root) const;
    bool phi_edge_contradicts_ctx(BlockId phi_blk, BlockId pred) const;
    bool non_increasing(ValueId v, ValueId u, int depth = 0) const;
    bool apart_for_every_value(const Site& p, const Site& q, ValueId u, uint32_t hi);
    bool apart_for_const_phi(const Site& p, const Site& q, ValueId u, const std::vector<uint32_t>& vals);
    bool range_of(const Site& s, uint64_t& lo, uint64_t& hi);
    bool one_lane(const Site& p, const Site& q) const {
        if (p.active == ~0u || q.active == ~0u)
            return false;
        for (uint32_t w0 = 0; w0 < threads; w0 += W) {
            uint32_t n = 0;
            for (uint32_t t = w0; t < std::min(threads, w0 + W); t++)
                n += (tabs[p.active][t] | tabs[q.active][t]) != 0;
            if (n > 1)
                return false;
        }
        return true;
    }
    bool ranges_apart(const Site& p, const Site& q) {
        uint64_t a0, a1, b0, b1;
        return range_of(p, a0, a1) && range_of(q, b0, b1) && (a1 <= b0 || b1 <= a0);
    }
    void collect_sites();
    void repair_culled_identity_inits();
    std::vector<uint8_t> hazard_targets(bool stop_at_first, std::vector<std::vector<uint32_t>>* p_targets = nullptr);
    void mark_bounds(uint32_t& in_bounds);
    void compute_lds_zero();
};

} // namespace xlat::ir::lds_detail
