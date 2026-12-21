// Step 8a2: Bounded AST + boolean simplifier for diamond nested OpSelect flattening.
#include "spv_opt_internal.h"

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xlat::ir::spv_opt {

namespace {

constexpr int kMaxSelectDepth = 8;
constexpr uint32_t kMaxSelectNodes = 32;
constexpr uint32_t kMaxReachNodes = 64;
constexpr uint32_t kMaxBoolNodes = 512;
constexpr uint32_t kNoAstNode = ~0u;

struct SelectDef {
    uint32_t rty = 0, c = 0, t = 0, f = 0;
};

// Bounded AST + boolean simplifier for Step 8a2 (general multi-level & both-sides OpSelect diamond flattening).
struct SelectFlattener {
    enum class BK : uint8_t { Const, Var, Not, And, Or };
    struct BoolNode {
        BK k = BK::Const;
        uint32_t a = 0; // Const: 0/1; Var: SPIR-V ID; Not: child idx; And/Or: lhs idx
        uint32_t b = 0; // And/Or: rhs idx
    };
    struct AstNode {
        bool is_leaf = true;
        uint32_t val = 0; // Leaf: SPIR-V ID; Sel: BoolNode idx
        uint32_t t = 0;   // Sel: true AstNode idx
        uint32_t f = 0;   // Sel: false AstNode idx
    };
    struct EnvEntry {
        uint32_t var_id;
        bool val;
    };
    struct LeafCount {
        uint32_t id;
        uint32_t cnt;
    };

    std::vector<BoolNode> b_nodes;
    std::vector<uint32_t> known_bool_id; // parallel to b_nodes: existing dominating SPIR-V ID if known
    std::unordered_map<uint64_t, uint32_t> b_intern;
    std::vector<AstNode> a_nodes;
    std::vector<EnvEntry> env;
    std::vector<uint32_t> emitted_bool_id;
    std::vector<uint32_t> reach_t, reach_f, stop_ids, const_shared;
    std::vector<std::pair<uint32_t, int>> bfs_q;
    std::unordered_map<uint32_t, uint8_t> rootvar_memo;
    std::unordered_map<uint32_t, uint8_t> expand_memo;
    bool overflowed = false;

    void reset() {
        b_nodes.clear();
        known_bool_id.clear();
        b_intern.clear();
        a_nodes.clear();
        env.clear();
        overflowed = false;
        // Fixed indices: 0 = Const(false), 1 = Const(true).
        b_nodes.push_back({BK::Const, 0u, 0u});
        known_bool_id.push_back(0u);
        b_nodes.push_back({BK::Const, 1u, 0u});
        known_bool_id.push_back(0u);
    }

    uint32_t mk_bool_raw(BK k, uint32_t a, uint32_t b) {
        if ((k == BK::And || k == BK::Or) && a > b)
            std::swap(a, b);
        const uint64_t key = (uint64_t(k) << 60) | (uint64_t(a) << 30) | uint64_t(b);
        if (auto it = b_intern.find(key); it != b_intern.end())
            return it->second;
        if (b_nodes.size() >= kMaxBoolNodes) {
            overflowed = true;
            return 0u;
        }
        const uint32_t idx = uint32_t(b_nodes.size());
        b_nodes.push_back({k, a, b});
        known_bool_id.push_back(0u);
        b_intern.emplace(key, idx);
        return idx;
    }

    uint32_t b_var(uint32_t id) { return mk_bool_raw(BK::Var, id, 0u); }

    uint32_t b_not(uint32_t e) {
        if (e == 0u)
            return 1u;
        if (e == 1u)
            return 0u;
        if (b_nodes[e].k == BK::Not)
            return b_nodes[e].a;
        return mk_bool_raw(BK::Not, e, 0u);
    }

    bool is_not_pair(uint32_t x, uint32_t y) const {
        return (b_nodes[x].k == BK::Not && b_nodes[x].a == y) || (b_nodes[y].k == BK::Not && b_nodes[y].a == x);
    }

    uint32_t b_and(uint32_t a, uint32_t b) {
        if (a == 0u || b == 0u)
            return 0u;
        if (a == 1u)
            return b;
        if (b == 1u)
            return a;
        if (a == b)
            return a;
        if (is_not_pair(a, b))
            return 0u;
        const BoolNode na = b_nodes[a];
        const BoolNode nb = b_nodes[b];
        if (nb.k == BK::Or) {
            if (nb.a == a || nb.b == a)
                return a;
            if (is_not_pair(nb.a, a))
                return b_and(a, nb.b);
            if (is_not_pair(nb.b, a))
                return b_and(a, nb.a);
        }
        if (na.k == BK::Or) {
            if (na.a == b || na.b == b)
                return b;
            if (is_not_pair(na.a, b))
                return b_and(b, na.b);
            if (is_not_pair(na.b, b))
                return b_and(b, na.a);
        }
        if (nb.k == BK::And) {
            if (nb.a == a || nb.b == a)
                return b;
            if (is_not_pair(nb.a, a) || is_not_pair(nb.b, a))
                return 0u;
        }
        if (na.k == BK::And) {
            if (na.a == b || na.b == b)
                return a;
            if (is_not_pair(na.a, b) || is_not_pair(na.b, b))
                return 0u;
        }
        return mk_bool_raw(BK::And, a, b);
    }

    uint32_t b_or(uint32_t a, uint32_t b) {
        if (a == 1u || b == 1u)
            return 1u;
        if (a == 0u)
            return b;
        if (b == 0u)
            return a;
        if (a == b)
            return a;
        if (is_not_pair(a, b))
            return 1u;
        const BoolNode na = b_nodes[a];
        const BoolNode nb = b_nodes[b];
        // Factoring: (c && x) || (!c && x) -> x, and (c && x) || (c && y) -> c && (x || y).
        if (na.k == BK::And && nb.k == BK::And) {
            const uint32_t aa[2] = {na.a, na.b};
            const uint32_t bb[2] = {nb.a, nb.b};
            for (int i = 0; i < 2; i++) {
                for (int j = 0; j < 2; j++) {
                    if (is_not_pair(aa[i], bb[j]) && aa[1 - i] == bb[1 - j])
                        return aa[1 - i];
                }
            }
            for (int i = 0; i < 2; i++) {
                for (int j = 0; j < 2; j++) {
                    if (aa[i] == bb[j])
                        return b_and(aa[i], b_or(aa[1 - i], bb[1 - j]));
                }
            }
        }
        // Absorption: a || (a && y) -> a;  a || (!a && y) -> a || y.
        if (nb.k == BK::And) {
            if (nb.a == a || nb.b == a)
                return a;
            if (is_not_pair(nb.a, a))
                return b_or(a, nb.b);
            if (is_not_pair(nb.b, a))
                return b_or(a, nb.a);
        }
        if (na.k == BK::And) {
            if (na.a == b || na.b == b)
                return b;
            if (is_not_pair(na.a, b))
                return b_or(b, na.b);
            if (is_not_pair(na.b, b))
                return b_or(b, na.a);
        }
        if (nb.k == BK::Or) {
            if (nb.a == a || nb.b == a)
                return b;
            if (is_not_pair(nb.a, a) || is_not_pair(nb.b, a))
                return 1u;
        }
        if (na.k == BK::Or) {
            if (na.a == b || na.b == b)
                return a;
            if (is_not_pair(na.a, b) || is_not_pair(na.b, b))
                return 1u;
        }
        return mk_bool_raw(BK::Or, a, b);
    }

    uint32_t unwrap_cond(uint32_t c_id, const std::vector<uint32_t>& not_of, const std::vector<uint8_t>& const_bool) {
        if (c_id < const_bool.size() && const_bool[c_id])
            return const_bool[c_id] == 2u ? 1u : 0u;
        uint32_t cur = c_id;
        bool neg = false;
        uint32_t last_not_id = 0;
        for (int hop = 0; hop < 8 && cur < not_of.size() && not_of[cur]; hop++) {
            last_not_id = cur;
            cur = not_of[cur];
            neg = !neg;
            if (cur < const_bool.size() && const_bool[cur])
                return ((const_bool[cur] == 2u) ^ neg) ? 1u : 0u;
        }
        const uint32_t base_idx = b_var(cur);
        if (last_not_id) {
            const uint32_t not_idx = b_not(base_idx);
            if (!known_bool_id[not_idx])
                known_bool_id[not_idx] = last_not_id;
            return neg ? not_idx : base_idx;
        }
        return base_idx;
    }

    uint32_t mk_leaf(uint32_t id) {
        for (uint32_t i = 0; i < a_nodes.size(); i++) {
            if (a_nodes[i].is_leaf && a_nodes[i].val == id)
                return i;
        }
        const uint32_t idx = uint32_t(a_nodes.size());
        a_nodes.push_back({true, id, 0u, 0u});
        return idx;
    }

    uint32_t mk_sel(uint32_t cond, uint32_t t, uint32_t f) {
        if (cond == 1u)
            return t;
        if (cond == 0u)
            return f;
        if (t == f)
            return t;
        for (uint32_t i = 0; i < a_nodes.size(); i++) {
            if (!a_nodes[i].is_leaf && a_nodes[i].val == cond && a_nodes[i].t == t && a_nodes[i].f == f)
                return i;
        }
        const uint32_t idx = uint32_t(a_nodes.size());
        a_nodes.push_back({false, cond, t, f});
        return idx;
    }

    uint32_t mk_sel_norm(uint32_t cond, uint32_t t, uint32_t f) {
        if (cond == 1u)
            return t;
        if (cond == 0u)
            return f;
        if (t == f)
            return t;
        if (b_nodes[cond].k == BK::Not && known_bool_id[cond] == 0u)
            return mk_sel(b_nodes[cond].a, f, t);
        return mk_sel(cond, t, f);
    }

    static uint32_t unwrap_base_var(uint32_t c_id, const std::vector<uint32_t>& not_of) {
        uint32_t cur = c_id;
        for (int hop = 0; hop < 8 && cur < not_of.size() && not_of[cur]; hop++)
            cur = not_of[cur];
        return cur;
    }

    static bool vec_contains(const std::vector<uint32_t>& v, uint32_t x) {
        for (uint32_t e : v)
            if (e == x)
                return true;
        return false;
    }

    bool prepare_selective_expand(uint32_t root_rid, uint32_t c2, uint32_t t_root, uint32_t f_root, uint32_t rty,
                                  uint32_t cty, const std::vector<SelectDef>& sel_def,
                                  const std::vector<uint32_t>& cur_ty, const std::vector<uint32_t>& not_of,
                                  const std::vector<uint8_t>& is_const_id) {
        auto is_exp = [&](uint32_t v) -> bool {
            return v < sel_def.size() && v != root_rid && sel_def[v].rty == rty && sel_def[v].c < cur_ty.size() &&
                   cur_ty[sel_def[v].c] == cty;
        };
        const uint32_t root_var = unwrap_base_var(c2, not_of);
        bool any_root_var = false;

        auto collect_reach = [&](uint32_t start, std::vector<uint32_t>& out) {
            out.clear();
            bfs_q.clear();
            out.push_back(start);
            bfs_q.push_back({start, 1});
            for (size_t head = 0; head < bfs_q.size(); head++) {
                const auto [v, d] = bfs_q[head];
                if (d >= kMaxSelectDepth || !is_exp(v))
                    continue;
                if (unwrap_base_var(sel_def[v].c, not_of) == root_var)
                    any_root_var = true;
                const uint32_t kids[2] = {sel_def[v].t, sel_def[v].f};
                for (uint32_t k : kids) {
                    if (!vec_contains(out, k) && out.size() < kMaxReachNodes) {
                        out.push_back(k);
                        bfs_q.push_back({k, d + 1});
                    }
                }
            }
        };

        collect_reach(t_root, reach_t);
        collect_reach(f_root, reach_f);

        stop_ids.clear();
        const_shared.clear();
        for (uint32_t v : reach_t) {
            if (!vec_contains(reach_f, v))
                continue;
            if (v < is_const_id.size() && is_const_id[v])
                const_shared.push_back(v);
            else
                stop_ids.push_back(v);
        }

        if (stop_ids.empty() && !any_root_var) {
            // Allow 2-distinct-leaf constant diamonds (e.g. sel(c2, sel(c1, A, 0), 0) -> sel(c2 && c1, A, 0)).
            if (!const_shared.empty()) {
                uint32_t d_leaves[4] = {};
                uint32_t n_dl = 0;
                auto add_dl = [&](uint32_t id) {
                    for (uint32_t k = 0; k < n_dl; k++)
                        if (d_leaves[k] == id)
                            return;
                    if (n_dl < 4)
                        d_leaves[n_dl++] = id;
                };
                for (uint32_t v : reach_t)
                    if (!is_exp(v))
                        add_dl(v);
                for (uint32_t v : reach_f)
                    if (!is_exp(v))
                        add_dl(v);
                if (n_dl <= 2u)
                    stop_ids = const_shared;
            }
            if (stop_ids.empty())
                return false;
        }

        rootvar_memo.clear();
        expand_memo.clear();

        auto uses_root_var = [&](uint32_t v, int d, auto&& self) -> bool {
            if (d >= kMaxSelectDepth || !is_exp(v))
                return false;
            if (auto it = rootvar_memo.find(v); it != rootvar_memo.end())
                return it->second != 0;
            bool res = (unwrap_base_var(sel_def[v].c, not_of) == root_var);
            if (!res)
                res = self(sel_def[v].t, d + 1, self) || self(sel_def[v].f, d + 1, self);
            rootvar_memo[v] = res ? 1u : 0u;
            return res;
        };

        auto compute_expand = [&](uint32_t v, int d, auto&& self) -> bool {
            if (d >= kMaxSelectDepth || !is_exp(v))
                return false;
            if (auto it = expand_memo.find(v); it != expand_memo.end())
                return it->second != 0;
            // Rule 1: stop expanding any OpSelect already shared on both sides (unless root_var repeats inside it).
            if (vec_contains(stop_ids, v)) {
                const bool r = any_root_var && uses_root_var(v, d, uses_root_var);
                expand_memo[v] = r ? 1u : 0u;
                return r;
            }
            // Rule 2: expand only OpSelects on a path to a shared node or repeated root_var.
            const uint32_t ct = sel_def[v].t, cf = sel_def[v].f;
            bool r = (any_root_var && unwrap_base_var(sel_def[v].c, not_of) == root_var) ||
                     vec_contains(stop_ids, ct) || vec_contains(stop_ids, cf);
            const bool rt = self(ct, d + 1, self);
            const bool rf = self(cf, d + 1, self);
            r = r || rt || rf;
            expand_memo[v] = r ? 1u : 0u;
            return r;
        };

        const bool et = compute_expand(t_root, 1, compute_expand);
        const bool ef = compute_expand(f_root, 1, compute_expand);
        return et || ef || vec_contains(stop_ids, t_root) || vec_contains(stop_ids, f_root);
    }

    uint32_t build_ast(uint32_t v, uint32_t root_rid, uint32_t rty, uint32_t cty, int depth, uint32_t& sel_cnt,
                       const std::vector<SelectDef>& sel_def, const std::vector<uint32_t>& cur_ty,
                       const std::vector<uint32_t>& not_of, const std::vector<uint8_t>& const_bool) {
        if (depth >= kMaxSelectDepth || sel_cnt >= kMaxSelectNodes || v >= sel_def.size() ||
            (depth > 0 && v == root_rid))
            return mk_leaf(v);
        if (depth > 0) {
            auto it = expand_memo.find(v);
            if (it == expand_memo.end() || it->second == 0)
                return mk_leaf(v);
        }
        const SelectDef& sd = sel_def[v];
        if (sd.rty != rty || sd.c >= cur_ty.size() || cur_ty[sd.c] != cty)
            return mk_leaf(v);
        sel_cnt++;
        const uint32_t c_idx = unwrap_cond(sd.c, not_of, const_bool);
        const uint32_t t_idx =
            build_ast(sd.t, root_rid, rty, cty, depth + 1, sel_cnt, sel_def, cur_ty, not_of, const_bool);
        const uint32_t f_idx =
            build_ast(sd.f, root_rid, rty, cty, depth + 1, sel_cnt, sel_def, cur_ty, not_of, const_bool);
        return mk_sel(c_idx, t_idx, f_idx);
    }

    uint32_t cond_base_var(uint32_t b_idx) const {
        const BoolNode& n = b_nodes[b_idx];
        if (n.k == BK::Var)
            return n.a;
        if (n.k == BK::Not && b_nodes[n.a].k == BK::Var)
            return b_nodes[n.a].a;
        return 0u;
    }

    bool ast_uses_cond_var(uint32_t ast_idx, uint32_t var_id) const {
        if (!var_id)
            return false;
        std::vector<uint8_t> seen(a_nodes.size(), 0);
        auto walk = [&](uint32_t idx, auto&& self) -> bool {
            if (idx >= seen.size() || seen[idx])
                return false;
            seen[idx] = 1;
            const AstNode& n = a_nodes[idx];
            if (n.is_leaf)
                return false;
            if (cond_base_var(n.val) == var_id)
                return true;
            return self(n.t, self) || self(n.f, self);
        };
        return walk(ast_idx, walk);
    }

    uint32_t eval_bool_env(uint32_t e) {
        if (env.empty() || e < 2u)
            return e;
        std::vector<uint32_t> memo(b_nodes.size(), kNoAstNode);
        auto walk = [&](uint32_t idx, auto&& self) -> uint32_t {
            if (idx < 2u)
                return idx;
            if (idx < memo.size() && memo[idx] != kNoAstNode)
                return memo[idx];
            const BoolNode n = b_nodes[idx];
            uint32_t res = idx;
            switch (n.k) {
            case BK::Const:
                res = idx;
                break;
            case BK::Var:
                for (const EnvEntry& kv : env) {
                    if (kv.var_id == n.a) {
                        res = kv.val ? 1u : 0u;
                        break;
                    }
                }
                break;
            case BK::Not:
                res = b_not(self(n.a, self));
                break;
            case BK::And:
                res = b_and(self(n.a, self), self(n.b, self));
                break;
            case BK::Or:
                res = b_or(self(n.a, self), self(n.b, self));
                break;
            }
            if (idx < memo.size())
                memo[idx] = res;
            return res;
        };
        return walk(e, walk);
    }

    uint32_t spec_known(uint32_t ast_idx) {
        const AstNode n = a_nodes[ast_idx];
        if (n.is_leaf)
            return ast_idx;
        const uint32_t c2 = eval_bool_env(n.val);
        if (c2 == 1u)
            return spec_known(n.t);
        if (c2 == 0u)
            return spec_known(n.f);
        uint32_t var_id = 0;
        bool t_val = true;
        if (b_nodes[c2].k == BK::Var) {
            var_id = b_nodes[c2].a;
            t_val = true;
        } else if (b_nodes[c2].k == BK::Not && b_nodes[b_nodes[c2].a].k == BK::Var) {
            var_id = b_nodes[b_nodes[c2].a].a;
            t_val = false;
        }
        uint32_t t2 = 0, f2 = 0;
        if (var_id) {
            env.push_back({var_id, t_val});
            t2 = spec_known(n.t);
            env.back().val = !t_val;
            f2 = spec_known(n.f);
            env.pop_back();
        } else {
            t2 = spec_known(n.t);
            f2 = spec_known(n.f);
        }
        return mk_sel(c2, t2, f2);
    }

    void count_leaves(uint32_t ast_idx, std::vector<LeafCount>& out) const {
        const AstNode& n = a_nodes[ast_idx];
        if (n.is_leaf) {
            for (LeafCount& lc : out) {
                if (lc.id == n.val) {
                    lc.cnt++;
                    return;
                }
            }
            out.push_back({n.val, 1u});
            return;
        }
        count_leaves(n.t, out);
        count_leaves(n.f, out);
    }

    uint32_t leaf_pred(uint32_t ast_idx, uint32_t target_v) {
        std::vector<uint32_t> memo(a_nodes.size(), kNoAstNode);
        auto walk = [&](uint32_t idx, auto&& self) -> uint32_t {
            if (idx < memo.size() && memo[idx] != kNoAstNode)
                return memo[idx];
            const AstNode n = a_nodes[idx];
            uint32_t res = 0;
            if (n.is_leaf) {
                res = n.val == target_v ? 1u : 0u;
            } else {
                const uint32_t pt = self(n.t, self);
                const uint32_t pf = self(n.f, self);
                res = (pt == pf) ? pt : b_or(b_and(n.val, pt), b_and(b_not(n.val), pf));
            }
            if (idx < memo.size())
                memo[idx] = res;
            return res;
        };
        return walk(ast_idx, walk);
    }

    uint32_t prune_leaf(uint32_t ast_idx, uint32_t target_v) {
        constexpr uint32_t kUnvisited = ~1u;
        std::vector<uint32_t> memo(a_nodes.size(), kUnvisited);
        auto walk = [&](uint32_t idx, auto&& self) -> uint32_t {
            if (idx < memo.size() && memo[idx] != kUnvisited)
                return memo[idx];
            const AstNode n = a_nodes[idx];
            uint32_t res = kNoAstNode;
            if (n.is_leaf) {
                res = n.val == target_v ? kNoAstNode : idx;
            } else {
                const uint32_t pt = self(n.t, self);
                const uint32_t pf = self(n.f, self);
                if (pt == kNoAstNode)
                    res = pf;
                else if (pf == kNoAstNode)
                    res = pt;
                else if (pt == pf)
                    res = pt;
                else
                    res = mk_sel(n.val, pt, pf);
            }
            if (idx < memo.size())
                memo[idx] = res;
            return res;
        };
        return walk(ast_idx, walk);
    }

    uint32_t bool_emit_cost(uint32_t root) const {
        if (b_nodes[root].k == BK::Not && known_bool_id[root] == 0u)
            root = b_nodes[root].a;
        std::vector<uint8_t> seen(b_nodes.size(), 0);
        uint32_t cost = 0;
        auto walk = [&](uint32_t idx, auto&& self) -> void {
            if (idx >= seen.size() || seen[idx])
                return;
            seen[idx] = 1;
            if (known_bool_id[idx] != 0u)
                return;
            const BoolNode& n = b_nodes[idx];
            if (n.k == BK::Const || n.k == BK::Var)
                return;
            cost++;
            self(n.a, self);
            if (n.k == BK::And || n.k == BK::Or)
                self(n.b, self);
        };
        walk(root, walk);
        return cost;
    }

    uint32_t flatten_ast(uint32_t ast, const std::vector<uint8_t>& is_const_id, int fuel = 16) {
        ast = spec_known(ast);
        if (a_nodes[ast].is_leaf || fuel <= 0)
            return ast;
        std::vector<LeafCount> cnts;
        count_leaves(ast, cnts);
        uint32_t v_pull = 0, best_cnt = 0;
        for (const LeafCount& lc : cnts) {
            if (lc.cnt < 2u)
                continue;
            if (lc.id < is_const_id.size() && is_const_id[lc.id])
                continue;
            if (lc.cnt > best_cnt || (lc.cnt == best_cnt && lc.id < v_pull)) {
                best_cnt = lc.cnt;
                v_pull = lc.id;
            }
        }
        // Collapse 2-distinct-leaf constant diamonds (e.g. sel(c2, sel(c1, A, 0), 0) -> sel(c2 && c1, A, 0)).
        if (!v_pull && cnts.size() == 2u && (cnts[0].cnt >= 2u || cnts[1].cnt >= 2u))
            v_pull = cnts[0].id;
        if (!v_pull)
            return ast;

        // When only 2 distinct leaves remain, choose the lower-cost predicate polarity (V0 vs V1).
        if (cnts.size() == 2u) {
            const uint32_t v0 = cnts[0].id, v1 = cnts[1].id;
            const uint32_t p0 = leaf_pred(ast, v0);
            const uint32_t p1 = leaf_pred(ast, v1);
            if (p0 == 1u || p1 == 0u)
                return mk_leaf(v0);
            if (p0 == 0u || p1 == 1u)
                return mk_leaf(v1);
            if (bool_emit_cost(p1) < bool_emit_cost(p0))
                return mk_sel_norm(p1, mk_leaf(v1), mk_leaf(v0));
            return mk_sel_norm(p0, mk_leaf(v0), mk_leaf(v1));
        }

        const uint32_t p = leaf_pred(ast, v_pull);
        const uint32_t rem = prune_leaf(ast, v_pull);
        if (rem == kNoAstNode || p == 1u)
            return mk_leaf(v_pull);
        const uint32_t flat_rem = flatten_ast(rem, is_const_id, fuel - 1);
        if (p == 0u)
            return flat_rem;
        const uint32_t res = mk_sel_norm(p, mk_leaf(v_pull), flat_rem);
        return cond_base_var(p) ? spec_known(res) : res;
    }

    uint32_t emit_bool(uint32_t b_idx, uint32_t cty, spv::Module& m, std::vector<uint32_t>& out_code) {
        if (emitted_bool_id[b_idx])
            return emitted_bool_id[b_idx];
        if (known_bool_id[b_idx]) {
            emitted_bool_id[b_idx] = known_bool_id[b_idx];
            return known_bool_id[b_idx];
        }
        const BoolNode& n = b_nodes[b_idx];
        uint32_t r = 0;
        if (n.k == BK::Var) {
            r = n.a;
        } else if (n.k == BK::Not) {
            const uint32_t a = emit_bool(n.a, cty, m, out_code);
            r = m.id();
            spv::Module::put(out_code, spv::OpLogicalNot, {cty, r, a});
        } else if (n.k == BK::And) {
            const uint32_t a = emit_bool(n.a, cty, m, out_code);
            const uint32_t b2 = emit_bool(n.b, cty, m, out_code);
            r = m.id();
            spv::Module::put(out_code, spv::OpLogicalAnd, {cty, r, a, b2});
        } else if (n.k == BK::Or) {
            const uint32_t a = emit_bool(n.a, cty, m, out_code);
            const uint32_t b2 = emit_bool(n.b, cty, m, out_code);
            r = m.id();
            spv::Module::put(out_code, spv::OpLogicalOr, {cty, r, a, b2});
        } else {
            r = m.c_bool(n.a != 0u);
        }
        emitted_bool_id[b_idx] = r;
        return r;
    }

    uint32_t emit_val(uint32_t ast_idx, uint32_t force_id, uint32_t rty, uint32_t cty, spv::Module& m,
                      std::vector<uint32_t>& out_code) {
        const AstNode& n = a_nodes[ast_idx];
        if (n.is_leaf)
            return n.val;
        const uint32_t c_id = emit_bool(n.val, cty, m, out_code);
        const uint32_t t_id = emit_val(n.t, 0u, rty, cty, m, out_code);
        const uint32_t f_id = emit_val(n.f, 0u, rty, cty, m, out_code);
        const uint32_t r = force_id ? force_id : m.id();
        spv::Module::put(out_code, spv::OpSelect, {rty, r, c_id, t_id, f_id});
        return r;
    }
};

} // namespace

void gvn_flatten_nested_selects(spv::Module& m, GvnModuleInfo& info) {
    auto& deco_bits = info.deco_bits;
    auto strip_removed_meta = [&](const std::vector<uint8_t>& dropped_ids) {
        spv_opt::strip_removed_meta(m, dropped_ids);
    };
    auto rebuild_deco_bits = [&]() { info.rebuild_deco_bits(m); };

    // 8a2. Flatten diamond nested OpSelects (single-side 2-/3+/multi-level and both-sides) and specialize repeated
    //      conditions across bounded OpSelect trees (depth <= 12, <= 64 internal select nodes):
    //        - Known-condition specialization collapses repeated/negated conditions along any root-to-leaf path.
    //        - Duplicate-leaf pull-up computes a simplified boolean path predicate P(V) (with absorption & factoring),
    //          prunes V-only branches into remainder R, and emits OpSelect(P(V), V, flatten(R)).
    //        - Multi-use inner OpSelects are left intact (Step 9 DCE sweeps any that become dead).
    //      Breaks chained data-width select dependencies and prevents NVIDIA Blackwell SM120 NVVM miscompiles
    //      (driver 617.42 under VK_EXT_descriptor_heap + MemoryModelVulkan) on 2-level, 3-level, and both-sides
    //      non-bool OpSelect diamonds.
    {
        const uint32_t g_bound = m.bound;
        std::vector<uint8_t> is_bool_ty(g_bound, 0);
        std::vector<uint32_t> glob_id_ty(g_bound, 0);
        std::vector<uint8_t> is_const_id(g_bound, 0);
        std::vector<uint8_t> const_bool(g_bound, 0); // 1 = false, 2 = true
        for (size_t i = 0; i < m.globals.size();) {
            const uint32_t wc = m.globals[i] >> 16, op = m.globals[i] & 0xffff;
            if (!wc || i + wc > m.globals.size())
                break;
            if (op == spv::OpTypeBool && wc == 2 && m.globals[i + 1] < g_bound) {
                is_bool_ty[m.globals[i + 1]] = 1;
            } else if (op == spv::OpTypeVector && wc == 4 && m.globals[i + 1] < g_bound && m.globals[i + 2] < g_bound &&
                       is_bool_ty[m.globals[i + 2]]) {
                is_bool_ty[m.globals[i + 1]] = 1;
            } else if ((op == spv::OpConstantTrue || op == spv::OpConstantFalse || op == spv::OpConstant ||
                        op == spv::OpConstantComposite || op == OpConstantNull || op == spv::OpUndef ||
                        op == OpSpecConstantTrue || op == OpSpecConstantFalse || op == 50u /*OpSpecConstant*/ ||
                        op == OpSpecConstantComposite || op == OpSpecConstantOp) &&
                       wc >= 3 && m.globals[i + 2] < g_bound) {
                const uint32_t cid = m.globals[i + 2];
                glob_id_ty[cid] = m.globals[i + 1];
                if (op != spv::OpUndef)
                    is_const_id[cid] = 1;
                if (op == spv::OpConstantFalse)
                    const_bool[cid] = 1;
                else if (op == spv::OpConstantTrue)
                    const_bool[cid] = 2;
            }
            i += wc;
        }
        SelectFlattener flattener;
        std::vector<SelectFlattener::LeafCount> lt_leaves, lf_leaves;
        for (int round = 0; round < 8; round++) {
            const uint32_t b = m.bound;
            std::vector<uint32_t> cur_ty(b, 0);
            const uint32_t gn = std::min<uint32_t>(b, uint32_t(glob_id_ty.size()));
            for (uint32_t k = 0; k < gn; k++)
                cur_ty[k] = glob_id_ty[k];
            std::vector<SelectDef> sel_def(b);
            std::vector<uint32_t> not_of(b, 0);
            for (size_t i = 0; i < m.code.size();) {
                const uint32_t wc = m.code[i] >> 16, op = m.code[i] & 0xffff;
                if (!wc || i + wc > m.code.size())
                    break;
                if (has_result_id(op) && wc >= 3) {
                    const uint32_t rty = m.code[i + 1], rid = m.code[i + 2];
                    if (rid < b) {
                        cur_ty[rid] = rty;
                        if (deco_bits[rid] == 0u) {
                            if (op == spv::OpSelect && wc == 6) {
                                sel_def[rid] = {rty, m.code[i + 3], m.code[i + 4], m.code[i + 5]};
                            } else if (op == spv::OpLogicalNot && wc == 4) {
                                not_of[rid] = m.code[i + 3];
                            }
                        }
                    }
                }
                i += wc;
            }

            std::vector<uint32_t> rep(b, 0);
            std::vector<uint8_t> drop(b, 0);
            std::vector<uint32_t> new_code;
            new_code.reserve(m.code.size() + 128);
            bool changed = false;
            bool any_rep = false;

            auto is_valid_bool_ty = [&](uint32_t ty) -> bool { return ty < is_bool_ty.size() && is_bool_ty[ty] != 0; };

            for (size_t i = 0; i < m.code.size();) {
                const uint32_t wc = m.code[i] >> 16, op = m.code[i] & 0xffff;
                if (!wc || i + wc > m.code.size())
                    break;
                if (op == spv::OpSelect && wc == 6) {
                    const uint32_t rty = m.code[i + 1], rid = m.code[i + 2];
                    const uint32_t c2 = m.code[i + 3], t = m.code[i + 4], f = m.code[i + 5];
                    if (rid < b && deco_bits[rid] == 0u && c2 < b && is_valid_bool_ty(cur_ty[c2])) {
                        uint32_t repl_id = 0;
                        if (t == f) {
                            repl_id = t;
                        } else if (c2 < const_bool.size() && const_bool[c2]) {
                            repl_id = (const_bool[c2] == 2u) ? t : f;
                        } else {
                            const uint32_t cty = cur_ty[c2];
                            auto is_exp = [&](uint32_t v) -> bool {
                                return v < b && v != rid && sel_def[v].rty == rty && sel_def[v].c < b &&
                                       cur_ty[sel_def[v].c] == cty;
                            };
                            if ((is_exp(t) || is_exp(f)) &&
                                flattener.prepare_selective_expand(rid, c2, t, f, rty, cty, sel_def, cur_ty, not_of,
                                                                   is_const_id)) {
                                flattener.reset();
                                uint32_t sel_cnt = 1u;
                                const uint32_t c_idx = flattener.unwrap_cond(c2, not_of, const_bool);
                                const uint32_t orig_t = flattener.build_ast(t, rid, rty, cty, 1, sel_cnt, sel_def,
                                                                            cur_ty, not_of, const_bool);
                                const uint32_t orig_f = flattener.build_ast(f, rid, rty, cty, 1, sel_cnt, sel_def,
                                                                            cur_ty, not_of, const_bool);
                                const uint32_t orig_ast = flattener.mk_sel(c_idx, orig_t, orig_f);
                                const uint32_t root_var = flattener.cond_base_var(c_idx);
                                const bool root_cond_repeats = flattener.ast_uses_cond_var(orig_t, root_var) ||
                                                               flattener.ast_uses_cond_var(orig_f, root_var);

                                lt_leaves.clear();
                                lf_leaves.clear();
                                flattener.count_leaves(orig_t, lt_leaves);
                                flattener.count_leaves(orig_f, lf_leaves);
                                bool shares_nonconst = false;
                                bool shares_any = false;
                                uint32_t distinct_cnt = uint32_t(lt_leaves.size());
                                for (const auto& rf : lf_leaves) {
                                    bool found = false;
                                    for (const auto& lt : lt_leaves) {
                                        if (lt.id == rf.id) {
                                            found = true;
                                            shares_any = true;
                                            if (rf.id >= is_const_id.size() || !is_const_id[rf.id])
                                                shares_nonconst = true;
                                            break;
                                        }
                                    }
                                    if (!found)
                                        distinct_cnt++;
                                }

                                const bool trigger = flattener.a_nodes[orig_ast].is_leaf || root_cond_repeats ||
                                                     shares_nonconst || (shares_any && distinct_cnt <= 2u);
                                if (trigger && !flattener.overflowed) {
                                    const uint32_t flat = flattener.flatten_ast(orig_ast, is_const_id);
                                    if (!flattener.overflowed) {
                                        if (flattener.a_nodes[flat].is_leaf) {
                                            repl_id = flattener.a_nodes[flat].val;
                                        } else if (flat == orig_t) {
                                            repl_id = t;
                                        } else if (flat == orig_f) {
                                            repl_id = f;
                                        } else if (flat != orig_ast) {
                                            flattener.emitted_bool_id.assign(flattener.b_nodes.size(), 0u);
                                            flattener.emit_val(flat, rid, rty, cty, m, new_code);
                                            changed = true;
                                            i += wc;
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                        if (repl_id) {
                            rep[rid] = repl_id;
                            drop[rid] = 1;
                            any_rep = true;
                            changed = true;
                            i += wc;
                            continue;
                        }
                    }
                }
                new_code.insert(new_code.end(), m.code.begin() + ptrdiff_t(i), m.code.begin() + ptrdiff_t(i + wc));
                i += wc;
            }
            if (!changed)
                break;
            if (any_rep) {
                auto resolve_r = [&](uint32_t id) -> uint32_t {
                    uint32_t r = id;
                    for (int hop = 0; hop < 32 && r < b && rep[r]; hop++)
                        r = rep[r];
                    return r;
                };
                for (size_t i = 0; i < new_code.size();) {
                    const uint32_t wc = new_code[i] >> 16, op = new_code[i] & 0xffff;
                    if (!wc || i + wc > new_code.size())
                        break;
                    for_each_id_operand(op, wc, [&](uint32_t k) {
                        const uint32_t id = new_code[i + k];
                        if (id < b && rep[id])
                            new_code[i + k] = resolve_r(id);
                    });
                    i += wc;
                }
                strip_removed_meta(drop);
            }
            m.code = std::move(new_code);
            rebuild_deco_bits();
        }
    }
}

} // namespace xlat::ir::spv_opt
