#pragma once

// Augmented AVL interval tree over half-open address ranges [lo, hi), keyed uniquely by (lo, Value).
// Supports O(log N) iterative insert/erase/exact-VA lookup and O(log N + hits) overlap queries regardless of the
// maximum interval length registered in the index, backed by an internal chunked slab free-list pool (zero
// per-insert/erase heap traffic).

#include <cstdint>
#include <functional>
#include <type_traits>

namespace host::gfx {

template <typename Value, typename Less = std::less<Value>> class IntervalIndex {
  public:
    IntervalIndex() = default;
    ~IntervalIndex() { release_slabs(); }
    IntervalIndex(const IntervalIndex&) = delete;
    IntervalIndex& operator=(const IntervalIndex&) = delete;

    bool empty() const noexcept { return root_ == nullptr; }
    size_t size() const noexcept { return count_; }
    uint64_t min_lo() const noexcept { return root_ ? root_->min_lo : 0; }
    uint64_t max_hi() const noexcept { return root_ ? root_->max_hi : 0; }

    void clear() noexcept {
        root_ = nullptr;
        count_ = 0;
        free_head_ = nullptr;
        if (!slabs_)
            return;
        // Free extra slabs beyond the head slab so peak spikes return memory while steady-state clear-and-refill
        // keeps one warm slab with zero heap allocations.
        while (Slab* nxt = slabs_->next) {
            slabs_->next = nxt->next;
            delete nxt;
        }
        if constexpr (!std::is_trivially_destructible_v<Value>) {
            for (uint32_t i = 0; i < slabs_->used; ++i)
                slabs_->nodes[i].val = Value{};
        }
        slabs_->used = 0;
    }

    void insert(uint64_t lo, uint64_t bytes, const Value& val) {
        const uint64_t hi = (lo <= UINT64_MAX - bytes) ? (lo + bytes) : UINT64_MAX;
        Node* path[64];
        uint8_t dir[64];
        int depth = 0;
        Node* cur = root_;
        while (cur) {
            const int c = cmp_key(lo, val, cur->lo, cur->val);
            if (c == 0) {
                cur->hi = hi;
                cur->val = val;
                update(cur);
                while (depth > 0) {
                    Node* p = path[--depth];
                    const uint64_t old_max = p->max_hi;
                    update(p);
                    if (p->max_hi == old_max)
                        break;
                }
                return;
            }
            path[depth] = cur;
            dir[depth] = (c < 0) ? 0u : 1u;
            ++depth;
            cur = (c < 0) ? cur->left : cur->right;
        }
        Node* child = alloc_node(lo, hi, val);
        ++count_;
        while (depth > 0) {
            --depth;
            Node* p = path[depth];
            if (dir[depth] == 0u)
                p->left = child;
            else
                p->right = child;
            update(p);
            child = rebalance(p);
        }
        root_ = child;
    }

    bool erase(uint64_t lo, const Value& val) noexcept {
        Node* path[64];
        uint8_t dir[64];
        int depth = 0;
        Node* cur = root_;
        while (cur) {
            const int c = cmp_key(lo, val, cur->lo, cur->val);
            if (c == 0)
                break;
            path[depth] = cur;
            dir[depth] = (c < 0) ? 0u : 1u;
            ++depth;
            cur = (c < 0) ? cur->left : cur->right;
        }
        if (!cur)
            return false;
        --count_;
        Node* child = nullptr;
        if (!cur->left || !cur->right) {
            child = cur->left ? cur->left : cur->right;
            free_node(cur);
        } else {
            const int target_depth = depth;
            path[depth] = cur;
            dir[depth] = 1u;
            ++depth;
            Node* succ = cur->right;
            while (succ->left) {
                path[depth] = succ;
                dir[depth] = 0u;
                ++depth;
                succ = succ->left;
            }
            child = succ->right;
            succ->left = cur->left;
            if (succ != cur->right) {
                succ->right = cur->right;
                path[target_depth] = succ;
            } else {
                --depth;
                update(succ);
                child = rebalance(succ);
            }
            free_node(cur);
        }
        while (depth > 0) {
            --depth;
            Node* p = path[depth];
            if (dir[depth] == 0u)
                p->left = child;
            else
                p->right = child;
            update(p);
            child = rebalance(p);
        }
        root_ = child;
        return true;
    }

    template <typename Fn> void query_overlap(uint64_t q_lo, uint64_t q_hi, Fn&& fn, uint64_t& visits) const {
        if (!root_ || q_lo >= q_hi || root_->max_hi <= q_lo)
            return;
        const Node* stk[64];
        int sp = 0;
        stk[sp++] = root_;
        while (sp > 0) {
            const Node* n = stk[--sp];
            ++visits;
            if (n->max_hi <= q_lo)
                continue;
            if (n->lo < q_hi && n->hi > q_lo)
                fn(n->val);
            if (n->right && n->lo < q_hi && n->right->max_hi > q_lo)
                stk[sp++] = n->right;
            if (n->left && n->left->max_hi > q_lo)
                stk[sp++] = n->left;
        }
    }

    template <typename Fn> void query_overlap(uint64_t q_lo, uint64_t q_hi, Fn&& fn) const {
        uint64_t visits = 0;
        query_overlap(q_lo, q_hi, std::forward<Fn>(fn), visits);
    }

    // Batch overlap query against sorted, non-overlapping half-open spans [get_lo(s), get_hi(s)).
    // Prunes leading/trailing disjoint spans against each subtree's [min_lo, max_hi) in O(log K) so an entire
    // batch outside or between tree clusters visits O(1) to O(log N) nodes instead of K * O(log N), and every tree
    // node is visited at most once. Invokes fn(span_index, val) for every overlapping (span, interval) pair.
    template <typename Span, typename GetLo, typename GetHi, typename Fn>
    void query_overlap_sorted(const Span* spans, size_t count, GetLo&& get_lo, GetHi&& get_hi, Fn&& fn,
                              uint64_t& visits) const {
        if (!root_ || !spans || count == 0)
            return;
        if (get_hi(spans[count - 1]) <= root_->min_lo || get_lo(spans[0]) >= root_->max_hi)
            return;
        auto first_hi_gt = [&](size_t b, size_t e, uint64_t x) noexcept -> size_t {
            if (b < e && get_hi(spans[b]) > x)
                return b;
            size_t lo = b, hi = e;
            while (lo < hi) {
                const size_t mid = lo + ((hi - lo) >> 1);
                if (get_hi(spans[mid]) <= x)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            return lo;
        };
        auto first_lo_ge = [&](size_t b, size_t e, uint64_t x) noexcept -> size_t {
            if (b < e && get_lo(spans[e - 1]) < x)
                return e;
            size_t lo = b, hi = e;
            while (lo < hi) {
                const size_t mid = lo + ((hi - lo) >> 1);
                if (get_lo(spans[mid]) < x)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            return lo;
        };
        struct Frame {
            const Node* node;
            size_t b;
            size_t e;
        };
        Frame stk[64];
        int sp = 0;
        stk[sp++] = {root_, 0, count};
        while (sp > 0) {
            const Frame f = stk[--sp];
            const Node* n = f.node;
            size_t b = first_hi_gt(f.b, f.e, n->min_lo);
            if (b >= f.e)
                continue;
            size_t e = first_lo_ge(b, f.e, n->max_hi);
            if (b >= e)
                continue;
            ++visits;
            if (get_hi(spans[e - 1]) > n->lo && get_lo(spans[b]) < n->hi) {
                for (size_t i = first_hi_gt(b, e, n->lo); i < e && get_lo(spans[i]) < n->hi; ++i)
                    fn(i, n->val);
            }
            if (n->right && get_hi(spans[e - 1]) > n->right->min_lo && get_lo(spans[b]) < n->right->max_hi)
                stk[sp++] = {n->right, b, e};
            if (n->left && get_hi(spans[e - 1]) > n->left->min_lo && get_lo(spans[b]) < n->left->max_hi)
                stk[sp++] = {n->left, b, e};
        }
    }

    template <typename Fn> void find_by_va(uint64_t va, Fn&& fn) const {
        if (!root_)
            return;
        const Node* stk[64];
        int sp = 0;
        stk[sp++] = root_;
        while (sp > 0) {
            const Node* n = stk[--sp];
            if (va < n->lo) {
                if (n->left)
                    stk[sp++] = n->left;
            } else if (va > n->lo) {
                if (n->right)
                    stk[sp++] = n->right;
            } else {
                if (fn(n->val))
                    return;
                if (n->right)
                    stk[sp++] = n->right;
                if (n->left)
                    stk[sp++] = n->left;
            }
        }
    }

    template <typename Fn> void for_each(Fn&& fn) const {
        if (!root_)
            return;
        const Node* stk[64];
        int sp = 0;
        stk[sp++] = root_;
        while (sp > 0) {
            const Node* n = stk[--sp];
            fn(n->val);
            if (n->right)
                stk[sp++] = n->right;
            if (n->left)
                stk[sp++] = n->left;
        }
    }

  private:
    static constexpr uint32_t kSlabNodes = 64;

    struct Node {
        uint64_t lo = 0;
        uint64_t hi = 0;
        uint64_t min_lo = 0;
        uint64_t max_hi = 0;
        Value val{};
        Node* left = nullptr;
        Node* right = nullptr;
        int height = 1;
    };

    struct Slab {
        Slab* next = nullptr;
        uint32_t used = 0;
        Node nodes[kSlabNodes]{};
    };

    Node* root_ = nullptr;
    size_t count_ = 0;
    Slab* slabs_ = nullptr;
    Node* free_head_ = nullptr;

    Node* alloc_node(uint64_t lo, uint64_t hi, const Value& val) {
        Node* n = free_head_;
        if (n) {
            free_head_ = n->left;
        } else {
            if (!slabs_ || slabs_->used == kSlabNodes) {
                auto* s = new Slab{};
                s->next = slabs_;
                slabs_ = s;
            }
            n = &slabs_->nodes[slabs_->used++];
        }
        n->lo = lo;
        n->hi = hi;
        n->min_lo = lo;
        n->max_hi = hi;
        n->val = val;
        n->left = nullptr;
        n->right = nullptr;
        n->height = 1;
        return n;
    }

    void free_node(Node* n) noexcept {
        if constexpr (!std::is_trivially_destructible_v<Value>)
            n->val = Value{};
        n->left = free_head_;
        free_head_ = n;
    }

    void release_slabs() noexcept {
        root_ = nullptr;
        count_ = 0;
        free_head_ = nullptr;
        while (Slab* s = slabs_) {
            slabs_ = s->next;
            delete s;
        }
    }

    static int cmp_key(uint64_t a_lo, const Value& a_val, uint64_t b_lo, const Value& b_val) noexcept {
        if (a_lo != b_lo)
            return a_lo < b_lo ? -1 : 1;
        Less less{};
        if (less(a_val, b_val))
            return -1;
        if (less(b_val, a_val))
            return 1;
        return 0;
    }

    static int height_of(const Node* n) noexcept { return n ? n->height : 0; }

    static void update(Node* n) noexcept {
        const int hl = height_of(n->left);
        const int hr = height_of(n->right);
        n->height = 1 + (hl > hr ? hl : hr);
        n->min_lo = n->left ? n->left->min_lo : n->lo;
        uint64_t m = n->hi;
        if (n->left && n->left->max_hi > m)
            m = n->left->max_hi;
        if (n->right && n->right->max_hi > m)
            m = n->right->max_hi;
        n->max_hi = m;
    }

    static Node* rotate_right(Node* y) noexcept {
        Node* x = y->left;
        y->left = x->right;
        x->right = y;
        update(y);
        update(x);
        return x;
    }

    static Node* rotate_left(Node* x) noexcept {
        Node* y = x->right;
        x->right = y->left;
        y->left = x;
        update(x);
        update(y);
        return y;
    }

    static Node* rebalance(Node* n) noexcept {
        const int bf = height_of(n->left) - height_of(n->right);
        if (bf > 1) {
            if (height_of(n->left->left) < height_of(n->left->right))
                n->left = rotate_left(n->left);
            return rotate_right(n);
        }
        if (bf < -1) {
            if (height_of(n->right->right) < height_of(n->right->left))
                n->right = rotate_right(n->right);
            return rotate_left(n);
        }
        return n;
    }
};

} // namespace host::gfx
