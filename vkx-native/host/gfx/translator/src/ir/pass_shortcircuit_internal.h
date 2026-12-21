// Shared internal types (ROBDD, ExprArena, RegionAnalyzer) for pass_shortcircuit.cpp and
// pass_shortcircuit_synth.cpp.
#pragma once

#include "ir.h"
#include "pass.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xlat::ir::shortcircuit_detail {

constexpr uint32_t kNo = 0xffffffffu;
constexpr uint32_t kHitVarBase = 1024u;
constexpr uint32_t kExtraHitBase = 2048u;
constexpr uint32_t kMaxBddNodes = 500000u;
constexpr uint32_t kMaxAtoms = 512u;
constexpr uint32_t kMaxCanonicalLoads = 16u;
constexpr uint32_t kMaxExits = 4u;
constexpr uint32_t kMaxGuardBddNodes = 64u;
constexpr size_t kMaxPolyTerms = 64u;

// -------------------------------------------------------------------------------------------------------------------
// 1. Reduced Ordered Binary Decision Diagram (ROBDD) with hard node budget
// -------------------------------------------------------------------------------------------------------------------
struct Robdd {
    struct Node {
        uint32_t var = 0;
        uint32_t lo = 0;
        uint32_t hi = 0;
    };

    struct TripleHash {
        size_t operator()(uint64_t k) const noexcept {
            k ^= k >> 33;
            k *= 0xff51afd7ed558ccdull;
            k ^= k >> 33;
            k *= 0xc4ceb9fe1a85ec53ull;
            k ^= k >> 33;
            return size_t(k);
        }
    };

    struct NodeKey {
        uint32_t var, lo, hi;
        bool operator==(const NodeKey& o) const noexcept { return var == o.var && lo == o.lo && hi == o.hi; }
    };
    struct NodeKeyHash {
        size_t operator()(const NodeKey& k) const noexcept {
            uint64_t h = uint64_t(k.var) * 0x9e3779b97f4a7c15ull;
            h ^= uint64_t(k.lo) * 0xbf58476d1ce4e5b9ull;
            h ^= uint64_t(k.hi) * 0x94d049bb133111ebull;
            return size_t(h ^ (h >> 32));
        }
    };

    std::vector<Node> nodes; // 0 = FALSE, 1 = TRUE
    std::unordered_map<NodeKey, uint32_t, NodeKeyHash> unique_tbl;
    std::unordered_map<uint64_t, uint32_t, TripleHash> apply_cache;
    std::vector<uint32_t> not_cache;
    bool overflow = false;

    Robdd() {
        nodes.reserve(4096);
        nodes.push_back({0, 0, 0});
        nodes.push_back({1, 1, 1});
        not_cache = {1, 0};
    }

    uint32_t mk(uint32_t var, uint32_t lo, uint32_t hi) {
        if (overflow)
            return 0;
        if (lo == hi)
            return lo;
        NodeKey k{var, lo, hi};
        if (auto it = unique_tbl.find(k); it != unique_tbl.end())
            return it->second;
        if (nodes.size() >= kMaxBddNodes) {
            overflow = true;
            return 0;
        }
        const uint32_t id = uint32_t(nodes.size());
        nodes.push_back({var, lo, hi});
        not_cache.push_back(kNo);
        unique_tbl.emplace(k, id);
        return id;
    }

    uint32_t var(uint32_t v) { return mk(v, 0, 1); }

    uint32_t neg(uint32_t u) {
        if (overflow)
            return 0;
        if (u < not_cache.size() && not_cache[u] != kNo)
            return not_cache[u];
        const Node n = nodes[u];
        const uint32_t r = mk(n.var, neg(n.lo), neg(n.hi));
        if (!overflow)
            not_cache[u] = r;
        return r;
    }

    // op: 0 = AND, 1 = OR, 2 = XOR
    uint32_t apply(uint32_t op, uint32_t u, uint32_t v) {
        if (overflow)
            return 0;
        if (op == 0) {
            if (u == 0 || v == 0)
                return 0;
            if (u == 1)
                return v;
            if (v == 1)
                return u;
            if (u == v)
                return u;
            if (u > v)
                std::swap(u, v);
        } else if (op == 1) {
            if (u == 1 || v == 1)
                return 1;
            if (u == 0)
                return v;
            if (v == 0)
                return u;
            if (u == v)
                return u;
            if (u > v)
                std::swap(u, v);
        } else {
            if (u == 0)
                return v;
            if (v == 0)
                return u;
            if (u == v)
                return 0;
            if (u == 1)
                return neg(v);
            if (v == 1)
                return neg(u);
            if (u > v)
                std::swap(u, v);
        }
        const uint64_t key = (uint64_t(op) << 60) | (uint64_t(u) << 30) | uint64_t(v);
        if (auto it = apply_cache.find(key); it != apply_cache.end())
            return it->second;
        const uint32_t vu = u >= 2 ? nodes[u].var : kNo;
        const uint32_t vv = v >= 2 ? nodes[v].var : kNo;
        const uint32_t top = std::min(vu, vv);
        const uint32_t u0 = (vu == top) ? nodes[u].lo : u;
        const uint32_t u1 = (vu == top) ? nodes[u].hi : u;
        const uint32_t v0 = (vv == top) ? nodes[v].lo : v;
        const uint32_t v1 = (vv == top) ? nodes[v].hi : v;
        const uint32_t lo = apply(op, u0, v0);
        const uint32_t hi = apply(op, u1, v1);
        const uint32_t r = mk(top, lo, hi);
        if (!overflow)
            apply_cache.emplace(key, r);
        return r;
    }

    uint32_t band(uint32_t u, uint32_t v) { return apply(0, u, v); }
    uint32_t bor(uint32_t u, uint32_t v) { return apply(1, u, v); }
    uint32_t bxor(uint32_t u, uint32_t v) { return apply(2, u, v); }
    uint32_t ite(uint32_t c, uint32_t t, uint32_t f) { return bor(band(c, t), band(neg(c), f)); }

    uint32_t restrict_false_ge(uint32_t u, uint32_t min_var) {
        std::unordered_map<uint32_t, uint32_t> memo;
        std::function<uint32_t(uint32_t)> rec = [&](uint32_t x) -> uint32_t {
            if (overflow || x < 2)
                return x;
            if (auto it = memo.find(x); it != memo.end())
                return it->second;
            const Node n = nodes[x];
            uint32_t r = 0;
            if (n.var >= min_var)
                r = rec(n.lo);
            else
                r = mk(n.var, rec(n.lo), rec(n.hi));
            memo.emplace(x, r);
            return r;
        };
        return rec(u);
    }

    uint32_t exists_ge(uint32_t u, uint32_t min_var) {
        std::unordered_map<uint32_t, uint32_t> memo;
        std::function<uint32_t(uint32_t)> rec = [&](uint32_t x) -> uint32_t {
            if (overflow || x < 2)
                return x;
            if (auto it = memo.find(x); it != memo.end())
                return it->second;
            const Node n = nodes[x];
            uint32_t r = 0;
            if (n.var >= min_var)
                r = bor(rec(n.lo), rec(n.hi));
            else
                r = mk(n.var, rec(n.lo), rec(n.hi));
            memo.emplace(x, r);
            return r;
        };
        return rec(u);
    }

    // Standard BDD constrain/cofactor: returns r such that (r & care) == (u & care), smaller than u when care
    // constrains variables.
    uint32_t cofactor_mod(uint32_t u, uint32_t care) {
        std::unordered_map<uint64_t, uint32_t, TripleHash> memo;
        std::function<uint32_t(uint32_t, uint32_t)> rec = [&](uint32_t x, uint32_t c) -> uint32_t {
            if (overflow || c == 0)
                return 0;
            if (c == 1 || x < 2)
                return x;
            if (x == c)
                return 1;
            const uint64_t key = (uint64_t(x) << 30) | uint64_t(c);
            if (auto it = memo.find(key); it != memo.end())
                return it->second;
            const uint32_t vx = nodes[x].var;
            const uint32_t vc = nodes[c].var;
            const uint32_t top = std::min(vx, vc);
            const uint32_t x0 = (vx == top) ? nodes[x].lo : x;
            const uint32_t x1 = (vx == top) ? nodes[x].hi : x;
            const uint32_t c0 = (vc == top) ? nodes[c].lo : c;
            const uint32_t c1 = (vc == top) ? nodes[c].hi : c;
            uint32_t r = 0;
            if (c0 == 0)
                r = rec(x1, c1);
            else if (c1 == 0)
                r = rec(x0, c0);
            else
                r = mk(top, rec(x0, c0), rec(x1, c1));
            memo.emplace(key, r);
            return r;
        };
        return rec(u, care);
    }

    uint32_t count_nodes(uint32_t u, uint32_t cap) const {
        if (u < 2)
            return 0;
        std::unordered_set<uint32_t> seen;
        std::vector<uint32_t> st = {u};
        while (!st.empty()) {
            const uint32_t x = st.back();
            st.pop_back();
            if (x < 2 || !seen.insert(x).second)
                continue;
            if (seen.size() > cap)
                return cap + 1;
            st.push_back(nodes[x].lo);
            st.push_back(nodes[x].hi);
        }
        return uint32_t(seen.size());
    }

    bool has_var_ge(uint32_t u, uint32_t min_var) const {
        if (u < 2)
            return false;
        std::unordered_set<uint32_t> seen;
        std::vector<uint32_t> st = {u};
        while (!st.empty()) {
            const uint32_t x = st.back();
            st.pop_back();
            if (x < 2 || !seen.insert(x).second)
                continue;
            if (nodes[x].var >= min_var)
                return true;
            st.push_back(nodes[x].lo);
            st.push_back(nodes[x].hi);
        }
        return false;
    }
};

// -------------------------------------------------------------------------------------------------------------------
// 2. Canonical Interned Expression Algebra (Z/2^32Z polynomials, BitOr/BitAnd, UboWord, LoadRes, Leaf)
// -------------------------------------------------------------------------------------------------------------------
using ExprId = uint32_t;

enum class ExprKind : uint8_t {
    Leaf = 0, // pre-region or opaque ValueId
    Poly,     // sum of coeff * prod(ExprId) mod 2^32 (empty = 0; single {{}, c} = const c)
    BitOr,    // sorted unique args (len >= 2)
    BitAnd,   // sorted unique args (len >= 2)
    UboWord,  // Extract(UboLoad(root, imm, nresults), sub_idx)
    LoadRes,  // Extract(canonical load k, ext_idx), optionally via ReadFirstLane
    BinOp,    // general pure binary op on ExprIds
};

struct Expr {
    ExprKind kind = ExprKind::Leaf;
    ValueId val = 0;     // Leaf: vid; UboWord: root
    uint64_t imm = 0;    // UboWord/BinOp: imm
    uint8_t sub = 0;     // UboWord: extract idx; LoadRes: ext idx; BinOp: sub
    uint8_t aux = 0;     // UboWord: nresults; LoadRes: is_rfl; BinOp: Op cast
    uint32_t load_k = 0; // LoadRes: canonical load index
    std::vector<ExprId> args;
    std::vector<std::pair<std::vector<ExprId>, uint32_t>> terms; // Poly: sorted (monomial, non-zero coeff)

    bool operator==(const Expr& o) const noexcept {
        return kind == o.kind && val == o.val && imm == o.imm && sub == o.sub && aux == o.aux && load_k == o.load_k &&
               args == o.args && terms == o.terms;
    }
    bool operator<(const Expr& o) const noexcept {
        if (kind != o.kind)
            return kind < o.kind;
        if (val != o.val)
            return val < o.val;
        if (imm != o.imm)
            return imm < o.imm;
        if (sub != o.sub)
            return sub < o.sub;
        if (aux != o.aux)
            return aux < o.aux;
        if (load_k != o.load_k)
            return load_k < o.load_k;
        if (args != o.args)
            return args < o.args;
        return terms < o.terms;
    }
};

struct ExprArena {
    std::vector<Expr> exprs;
    std::map<Expr, ExprId> intern;
    ExprId c_zero = 0;
    ExprId c_neg1 = 0;

    ExprArena() {
        c_zero = mk_const(0u);
        c_neg1 = mk_const(0xffffffffu);
    }

    ExprId put(Expr e) {
        if (auto it = intern.find(e); it != intern.end())
            return it->second;
        const ExprId id = ExprId(exprs.size());
        exprs.push_back(e);
        intern.emplace(std::move(e), id);
        return id;
    }

    ExprId mk_leaf(ValueId v) {
        Expr e;
        e.kind = ExprKind::Leaf;
        e.val = v;
        return put(std::move(e));
    }

    ExprId mk_const(uint32_t c) {
        Expr e;
        e.kind = ExprKind::Poly;
        if (c != 0)
            e.terms.push_back({{}, c});
        return put(std::move(e));
    }

    ExprId mk_ubo(ValueId root, uint64_t imm, uint8_t ext_idx, uint8_t nresults) {
        Expr e;
        e.kind = ExprKind::UboWord;
        e.val = root;
        e.imm = imm;
        e.sub = ext_idx;
        e.aux = nresults;
        return put(std::move(e));
    }

    ExprId mk_load_res(uint32_t load_k, uint8_t ext_idx, bool is_rfl) {
        Expr e;
        e.kind = ExprKind::LoadRes;
        e.load_k = load_k;
        e.sub = ext_idx;
        e.aux = is_rfl ? 1 : 0;
        return put(std::move(e));
    }

    bool is_const(ExprId id, uint32_t& out) const {
        const Expr& e = exprs[id];
        if (e.kind != ExprKind::Poly)
            return false;
        if (e.terms.empty()) {
            out = 0;
            return true;
        }
        if (e.terms.size() == 1 && e.terms[0].first.empty()) {
            out = e.terms[0].second;
            return true;
        }
        return false;
    }

    std::map<std::vector<ExprId>, uint32_t> to_poly(ExprId id) const {
        std::map<std::vector<ExprId>, uint32_t> p;
        const Expr& e = exprs[id];
        if (e.kind == ExprKind::Poly) {
            for (const auto& [m, c] : e.terms)
                if (c != 0)
                    p[m] = c;
        } else {
            p[{id}] = 1u;
        }
        return p;
    }

    ExprId from_poly(const std::map<std::vector<ExprId>, uint32_t>& p) {
        std::vector<std::pair<std::vector<ExprId>, uint32_t>> terms;
        terms.reserve(p.size());
        for (const auto& [m, c] : p)
            if (c != 0)
                terms.push_back({m, c});
        if (terms.size() == 1 && terms[0].second == 1u && terms[0].first.size() == 1)
            return terms[0].first[0];
        Expr e;
        e.kind = ExprKind::Poly;
        e.terms = std::move(terms);
        return put(std::move(e));
    }

    ExprId mk_add(ExprId a, ExprId b, uint32_t b_scale = 1u) {
        auto p = to_poly(a);
        const auto pb = to_poly(b);
        for (const auto& [m, c] : pb) {
            const uint32_t nv = p[m] + c * b_scale;
            if (nv == 0)
                p.erase(m);
            else
                p[m] = nv;
        }
        if (p.size() > kMaxPolyTerms) {
            Expr e;
            e.kind = ExprKind::BinOp;
            e.aux = uint8_t(b_scale == 1u ? Op::IAdd : Op::ISub);
            e.args = {a, b};
            if (b_scale == 1u && e.args[0] > e.args[1])
                std::swap(e.args[0], e.args[1]);
            return put(std::move(e));
        }
        return from_poly(p);
    }

    ExprId mk_mul(ExprId a, ExprId b) {
        const auto pa = to_poly(a);
        const auto pb = to_poly(b);
        if (pa.empty() || pb.empty())
            return c_zero;
        if (pa.size() * pb.size() > kMaxPolyTerms) {
            Expr e;
            e.kind = ExprKind::BinOp;
            e.aux = uint8_t(Op::IMul);
            e.args = {a, b};
            if (e.args[0] > e.args[1])
                std::swap(e.args[0], e.args[1]);
            return put(std::move(e));
        }
        std::map<std::vector<ExprId>, uint32_t> out;
        for (const auto& [m1, c1] : pa) {
            for (const auto& [m2, c2] : pb) {
                std::vector<ExprId> m;
                m.reserve(m1.size() + m2.size());
                m.insert(m.end(), m1.begin(), m1.end());
                m.insert(m.end(), m2.begin(), m2.end());
                std::sort(m.begin(), m.end());
                const uint32_t nv = out[m] + c1 * c2;
                if (nv == 0)
                    out.erase(m);
                else
                    out[m] = nv;
            }
        }
        if (out.size() > kMaxPolyTerms) {
            Expr e;
            e.kind = ExprKind::BinOp;
            e.aux = uint8_t(Op::IMul);
            e.args = {a, b};
            if (e.args[0] > e.args[1])
                std::swap(e.args[0], e.args[1]);
            return put(std::move(e));
        }
        return from_poly(out);
    }

    ExprId mk_bitor(const std::vector<ExprId>& in) {
        std::vector<ExprId> flat;
        uint32_t const_bits = 0;
        for (ExprId x : in) {
            uint32_t cv = 0;
            if (is_const(x, cv)) {
                const_bits |= cv;
            } else if (exprs[x].kind == ExprKind::BitOr) {
                for (ExprId sub : exprs[x].args) {
                    if (is_const(sub, cv))
                        const_bits |= cv;
                    else
                        flat.push_back(sub);
                }
            } else {
                flat.push_back(x);
            }
        }
        if (const_bits == 0xffffffffu)
            return c_neg1;
        if (const_bits != 0)
            flat.push_back(mk_const(const_bits));
        std::sort(flat.begin(), flat.end());
        flat.erase(std::unique(flat.begin(), flat.end()), flat.end());
        if (flat.empty())
            return c_zero;
        if (flat.size() == 1)
            return flat[0];
        Expr e;
        e.kind = ExprKind::BitOr;
        e.args = std::move(flat);
        return put(std::move(e));
    }

    ExprId mk_bitand(const std::vector<ExprId>& in) {
        std::vector<ExprId> flat;
        uint32_t const_bits = 0xffffffffu;
        bool has_const = false;
        for (ExprId x : in) {
            uint32_t cv = 0;
            if (is_const(x, cv)) {
                const_bits &= cv;
                has_const = true;
            } else if (exprs[x].kind == ExprKind::BitAnd) {
                for (ExprId sub : exprs[x].args) {
                    if (is_const(sub, cv)) {
                        const_bits &= cv;
                        has_const = true;
                    } else {
                        flat.push_back(sub);
                    }
                }
            } else {
                flat.push_back(x);
            }
        }
        if (has_const && const_bits == 0)
            return c_zero;
        if (has_const && const_bits != 0xffffffffu)
            flat.push_back(mk_const(const_bits));
        std::sort(flat.begin(), flat.end());
        flat.erase(std::unique(flat.begin(), flat.end()), flat.end());
        if (flat.empty())
            return c_neg1;
        if (flat.size() == 1)
            return flat[0];
        Expr e;
        e.kind = ExprKind::BitAnd;
        e.args = std::move(flat);
        return put(std::move(e));
    }

    // Walk all Leaf/UboWord/LoadRes inside e.
    // Returns false if any Leaf/UboWord violates `dom_ok(vid)`.
    // Sets `load_k_out` to the unique canonical load referenced, or kNo if none, or kNo-1 if >=2 distinct loads.
    bool inspect(ExprId id, const std::function<bool(ValueId)>& dom_ok, uint32_t& load_k_out) const {
        load_k_out = kNo;
        std::vector<ExprId> st = {id};
        std::unordered_set<ExprId> vis;
        while (!st.empty()) {
            const ExprId cur = st.back();
            st.pop_back();
            if (!vis.insert(cur).second)
                continue;
            const Expr& e = exprs[cur];
            switch (e.kind) {
            case ExprKind::Leaf:
            case ExprKind::UboWord:
                if (!dom_ok(e.val))
                    return false;
                break;
            case ExprKind::LoadRes:
                if (load_k_out == kNo)
                    load_k_out = e.load_k;
                else if (load_k_out != e.load_k)
                    load_k_out = kNo - 1u;
                break;
            case ExprKind::Poly:
                for (const auto& [m, c] : e.terms)
                    for (ExprId x : m)
                        st.push_back(x);
                break;
            case ExprKind::BitOr:
            case ExprKind::BitAnd:
            case ExprKind::BinOp:
                for (ExprId x : e.args)
                    st.push_back(x);
                break;
            }
        }
        return true;
    }

    // True if every Leaf/UboWord in `id` has Scope >= ConsoleWave (valid for scalar-mode uniformity).
    bool is_wave_uniform(ExprId id, const IrModule& m) const {
        std::vector<ExprId> st = {id};
        std::unordered_set<ExprId> vis;
        while (!st.empty()) {
            const ExprId cur = st.back();
            st.pop_back();
            if (!vis.insert(cur).second)
                continue;
            const Expr& e = exprs[cur];
            switch (e.kind) {
            case ExprKind::Leaf:
            case ExprKind::UboWord:
                if (!e.val || e.val >= m.insts.size() || m.insts[e.val].scope < Scope::ConsoleWave)
                    return false;
                break;
            case ExprKind::LoadRes:
                if (!e.aux)
                    return false; // Raw load result may vary per lane (e.g. ADD_TID/swizzle); only RFL(LoadRes) is
                                  // uniform.
                break;
            case ExprKind::Poly:
                for (const auto& [m_, c] : e.terms)
                    for (ExprId x : m_)
                        st.push_back(x);
                break;
            case ExprKind::BitOr:
            case ExprKind::BitAnd:
            case ExprKind::BinOp:
                for (ExprId x : e.args)
                    st.push_back(x);
                break;
            }
        }
        return true;
    }
};

// -------------------------------------------------------------------------------------------------------------------
// 3. Canonical Boolean Atoms & Canonical Load Keys
// -------------------------------------------------------------------------------------------------------------------
enum class AtomKind : uint8_t {
    PreBool = 0, // B1 or Mask (SIMT lane bit) defined outside reg / in E
    ICmp,        // canonical ICmp(sub, a, b) over pre-region ExprIds
    MaskAnyOp, // non-uniform wave-level MaskAny(op(a, b)) over pre-region Masks (sub = Op: Copy/MaskNot/MaskAndN2/...)
};

struct AtomKey {
    AtomKind kind = AtomKind::PreBool;
    uint8_t sub = 0; // ICmp sub, or MaskAnyOp sub-op (0=direct, 1=MaskNot, 2=MaskAndN2, 3=MaskAnd, 4=MaskOr)
    uint32_t a = 0;  // ValueId or ExprId
    uint32_t b = 0;  // ValueId or ExprId

    bool operator==(const AtomKey& o) const noexcept { return kind == o.kind && sub == o.sub && a == o.a && b == o.b; }
    bool operator<(const AtomKey& o) const noexcept {
        if (kind != o.kind)
            return kind < o.kind;
        if (sub != o.sub)
            return sub < o.sub;
        if (a != o.a)
            return a < o.a;
        return b < o.b;
    }
};

struct CanonLoadKey {
    Op op = Op::BufLoadFmt;
    uint8_t sub = 0;
    uint32_t flags = 0; // lifter flags & 0xffffu
    uint64_t imm = 0;
    ExprId d[4] = {};
    ExprId vidx = 0;
    ExprId voff = 0;
    ExprId soff = 0;

    bool operator==(const CanonLoadKey& o) const noexcept {
        return op == o.op && sub == o.sub && flags == o.flags && imm == o.imm && d[0] == o.d[0] && d[1] == o.d[1] &&
               d[2] == o.d[2] && d[3] == o.d[3] && vidx == o.vidx && voff == o.voff && soff == o.soff;
    }
    bool operator<(const CanonLoadKey& o) const noexcept {
        if (op != o.op)
            return op < o.op;
        if (sub != o.sub)
            return sub < o.sub;
        if (flags != o.flags)
            return flags < o.flags;
        if (imm != o.imm)
            return imm < o.imm;
        for (int i = 0; i < 4; i++)
            if (d[i] != o.d[i])
                return d[i] < o.d[i];
        if (vidx != o.vidx)
            return vidx < o.vidx;
        if (voff != o.voff)
            return voff < o.voff;
        return soff < o.soff;
    }
};

struct HitTestSpec {
    bool valid = false;
    uint8_t icmp_sub = 0;
    ExprId lhs = 0;
    ExprId rhs = 0;
};

// Piecewise map: sorted list of (ExprId, non-zero bdd_id) partitioning an active mask.
using ValDist = std::vector<std::pair<ExprId, uint32_t>>;

bool is_disallowed_in_region(Op op);
bool is_candidate_load_op(Op op);
bool canonicalize_icmp(uint8_t sub, ExprId e0, ExprId e1, const ExprArena& arena, uint8_t& out_sub, ExprId& out_a,
                       ExprId& out_b, bool& out_neg, bool& const_out);

struct RegionAnalyzer {
    IrModule& m;
    const Cfg& g;
    BlockId entry_b = 0;
    std::vector<BlockId> topo; // blocks strictly inside reg, in topological order
    std::vector<uint8_t> in_reg;
    std::vector<BlockId> exits;
    std::vector<uint8_t> is_exit;

    bool is_scalar_mode = false;
    bool failed = false;

    Robdd bdd;
    ExprArena arena;
    std::map<AtomKey, uint32_t> atom_map;
    std::vector<AtomKey> atoms;

    std::map<CanonLoadKey, uint32_t> load_map;
    std::vector<CanonLoadKey> canon_loads;
    std::vector<ValueId> load_sample_vid;
    std::vector<HitTestSpec> hit_specs;
    std::vector<bool> load_used_rfl;
    uint32_t next_extra_hit = kExtraHitBase;

    // Symbolic state
    std::unordered_map<uint64_t, uint32_t> bdd_memo; // (vid << 30 | ctx_mask) -> bdd_id
    std::unordered_map<uint64_t, ValDist> eval_memo; // (vid << 30 | act) -> ValDist
    std::unordered_map<uint64_t, uint32_t> edge_bound;
    std::vector<uint32_t> reach;
    std::unordered_map<ValueId, uint32_t> load_vid_to_k;
    std::vector<uint8_t> is_uniform_mask; // scalar mode: Ty::Mask or u32 proven all-0 / all-~0 wave-uniform

    // Load tracking
    uint32_t total_load_sites = 0;
    uint32_t dup_load_count = 0;
    std::vector<uint32_t> load_cond;
    std::vector<std::unordered_set<uint32_t>> prec_edges;
    std::vector<uint32_t> load_order;
    std::vector<uint32_t> guard_bdd; // G[k] indexed by canonical load id
    uint32_t any_hit_bdd = 0;
    uint32_t no_hit_bdd = 0;

    // Proven exit decomposition
    std::vector<uint32_t> exit_reach;     // reach from reg|E to exit i
    std::vector<uint32_t> exit_hit_cond;  // A_i (simplified mod G_any)
    std::vector<uint32_t> exit_miss_cond; // B_i
    // Per exit i, per live Phi index in exits[i].phis: (V_hit, V_miss)
    std::vector<std::vector<std::pair<ExprId, ExprId>>> exit_phi_exprs;

    RegionAnalyzer(IrModule& mod, const Cfg& cfg, BlockId entry, std::vector<BlockId> reg_topo,
                   std::vector<uint8_t> in_r, std::vector<BlockId> ex, std::vector<uint8_t> is_ex)
        : m(mod), g(cfg), entry_b(entry), topo(std::move(reg_topo)), in_reg(std::move(in_r)), exits(std::move(ex)),
          is_exit(std::move(is_ex)), reach(mod.blocks.size(), 0), is_uniform_mask(mod.insts.size(), 0) {}

    bool dominates_entry(ValueId v) const;
    uint32_t get_atom_bdd(const AtomKey& k);
    uint32_t get_or_add_load(const CanonLoadKey& lk, ValueId sample_vid);
    ValDist merge_dist(const ValDist& raw);
    bool merge_agreeing(const std::vector<ValDist>& parts, ValDist& out);
    bool classify_mode();
    void compute_uniform_masks_scalar();
    bool make_mask_any_atom(ValueId mask_v, uint32_t& out_bdd);
    uint32_t make_icmp_bdd(uint8_t sub, const ValDist& p0, const ValDist& p1);
    uint32_t get_bdd(ValueId v, uint32_t ctx_mask);
    ValDist eval_bin(Op op, ValueId a0, ValueId a1, uint32_t act);
    ValDist eval_on(ValueId v, uint32_t act);
    void propagate_term(BlockId b, uint32_t rb, const std::vector<uint32_t>& cur_loaded,
                        std::vector<std::vector<uint32_t>>& loaded_before);
    bool prove(uint32_t min_loads);
};

void synthesize_shortcircuit_region(RegionAnalyzer& A);

} // namespace xlat::ir::shortcircuit_detail
