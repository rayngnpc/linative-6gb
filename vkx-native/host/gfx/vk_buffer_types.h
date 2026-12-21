#pragma once

// Native buffer descriptor view caches and API descriptor-slot sharded tracker types used by VkDeviceContext
// (aliased inside VkDeviceContext).

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <vector>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

#include "gfx/descriptor_heap.h"
#include "gfx/interval_index.h"
#include "gfx/native_buffer_abi.h"
#include "gfx/vk_device_types.h"
#include "gfx/vk_resources.h"

namespace host::gfx::vk_detail {

inline constexpr size_t kBufferSlotTrackerMax = 524288;
inline constexpr size_t kBufferSlotShards = 256;
inline constexpr unsigned kBufferSlotStripeShift = 8;   // 256 B (8 x 32 B descriptor slots) per stripe
inline constexpr size_t kBufferSlotChunkMaskWords = 16; // 1024 bits (128 B) covering 1 MiB VA chunks
inline constexpr unsigned kBufferSlotChunkShift = 20;   // 1 MiB per chunk bit

struct FlatBufferSlot {
    static constexpr uint64_t kUnindexedFlag = uint64_t{1} << 63;
    static constexpr uint64_t kNativeSlotFlag = uint64_t{1} << 62;
    static constexpr uint64_t kFlagMask = kUnindexedFlag | kNativeSlotFlag;
    uint64_t dest = 0;
    uint64_t data_lo = 0;
    uint64_t data_hi = 0;
    uint64_t created_unmap_seq = 0; // bit 63 = unindexed FrameArena data; bit 62 = real native w4..w7 written at `dest`

    uint64_t unmap_seq() const noexcept { return created_unmap_seq & ~kFlagMask; }
    bool is_unindexed() const noexcept { return (created_unmap_seq & kUnindexedFlag) != 0; }
    bool has_native_slot() const noexcept { return (created_unmap_seq & kNativeSlotFlag) != 0; }
    static uint64_t pack_seq(uint64_t seq, bool unindexed, bool has_native = false) noexcept {
        return (seq & ~kFlagMask) | (unindexed ? kUnindexedFlag : 0ull) | (has_native ? kNativeSlotFlag : 0ull);
    }
};

// Flat power-of-2 open-addressed index mapping descriptor `dest` VA (non-zero) -> dense index in
// `flat_entries`/`metas`. Replaces node-based `std::unordered_map` + `std::set` RB-tree on BufferSlotShard (zero
// per-slot heap allocs, zero prime-modulo division, tombstone-free backward-shift deletion).
struct FlatBufferSlotIndex {
    static constexpr uint32_t kNotFound = UINT32_MAX;
    struct Entry {
        uint64_t dest = 0; // 0 = empty
        uint32_t flat_idx = 0;
        uint32_t pad = 0;
    };

    std::vector<Entry> table;
    uint32_t count = 0;

    static size_t hash_dest(uint64_t dest) noexcept {
        uint64_t h = dest >> 4;
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ull;
        h ^= h >> 27;
        return size_t(h);
    }

    bool empty() const noexcept { return count == 0; }
    size_t size() const noexcept { return count; }

    void clear() noexcept {
        if (count != 0) {
            for (Entry& e : table)
                e.dest = 0;
            count = 0;
        }
    }

    uint32_t find(uint64_t dest) const noexcept {
        const size_t cap = table.size();
        if (!cap)
            return kNotFound;
        const size_t mask = cap - 1u;
        size_t pos = hash_dest(dest) & mask;
        for (;;) {
            const Entry& e = table[pos];
            if (e.dest == dest)
                return e.flat_idx;
            if (e.dest == 0)
                return kNotFound;
            pos = (pos + 1u) & mask;
        }
    }

    void update_flat_idx(uint64_t dest, uint32_t new_flat_idx) noexcept {
        const size_t mask = table.size() - 1u;
        size_t pos = hash_dest(dest) & mask;
        for (;;) {
            Entry& e = table[pos];
            if (e.dest == dest) {
                e.flat_idx = new_flat_idx;
                return;
            }
            pos = (pos + 1u) & mask;
        }
    }

    uint32_t& find_or_insert(uint64_t dest, bool& out_inserted) {
        if ((size_t(count) + 1u) * 2u > table.size())
            grow();
        const size_t mask = table.size() - 1u;
        size_t pos = hash_dest(dest) & mask;
        for (;;) {
            Entry& e = table[pos];
            if (e.dest == 0) {
                e.dest = dest;
                e.flat_idx = kNotFound;
                ++count;
                out_inserted = true;
                return e.flat_idx;
            }
            if (e.dest == dest) {
                out_inserted = false;
                return e.flat_idx;
            }
            pos = (pos + 1u) & mask;
        }
    }

    void insert(uint64_t dest, uint32_t flat_idx) {
        if ((size_t(count) + 1u) * 2u > table.size())
            grow();
        const size_t mask = table.size() - 1u;
        size_t pos = hash_dest(dest) & mask;
        for (;;) {
            Entry& e = table[pos];
            if (e.dest == 0) {
                e.dest = dest;
                e.flat_idx = flat_idx;
                ++count;
                return;
            }
            if (e.dest == dest) {
                e.flat_idx = flat_idx;
                return;
            }
            pos = (pos + 1u) & mask;
        }
    }

    void erase(uint64_t dest) noexcept {
        const size_t cap = table.size();
        if (!cap)
            return;
        const size_t mask = cap - 1u;
        size_t pos = hash_dest(dest) & mask;
        for (;;) {
            if (table[pos].dest == 0)
                return;
            if (table[pos].dest == dest) {
                // Tombstone-free backward-shift deletion.
                size_t cur = pos;
                size_t next = (cur + 1u) & mask;
                while (table[next].dest != 0) {
                    const size_t home = hash_dest(table[next].dest) & mask;
                    if (((cur - home) & mask) < ((next - home) & mask)) {
                        table[cur] = table[next];
                        cur = next;
                    }
                    next = (next + 1u) & mask;
                }
                table[cur] = {};
                --count;
                return;
            }
            pos = (pos + 1u) & mask;
        }
    }

  private:
    __attribute__((noinline)) void grow() {
        const size_t new_cap = table.empty() ? 16u : table.size() * 2u;
        const size_t new_mask = new_cap - 1u;
        std::vector<Entry> next(new_cap);
        for (const Entry& old : table) {
            if (old.dest == 0)
                continue;
            size_t p = hash_dest(old.dest) & new_mask;
            while (next[p].dest != 0)
                p = (p + 1u) & new_mask;
            next[p] = old;
        }
        table.swap(next);
    }
};

// Compact 8-byte writer-preferring adaptive RW spinlock for short sharded table critical sections (replaces 56-byte
// glibc pthread_rwlock_t / std::shared_mutex on 256 BufferSlotShards and 64 ShardedBufferViewCacheMap shards).
// Separating `waiting_writers_` from `state_` ensures nobody else mutates `state_` while `kWriterActive` is held,
// allowing `unlock()` to emit a single plain `store(0, release)` (1 cycle) instead of an atomic `lock and` (~25 cyc).
class AdaptiveRwSpinLock {
  public:
    void lock() noexcept {
        uint32_t expected = 0;
        if (__builtin_expect(state_.compare_exchange_strong(expected, kWriterActive, std::memory_order_acquire,
                                                            std::memory_order_relaxed),
                             1))
            return;
        lock_slow();
    }
    void unlock() noexcept { state_.store(0u, std::memory_order_release); }
    void lock_shared() noexcept {
        if (__builtin_expect(waiting_writers_.load(std::memory_order_relaxed) == 0u, 1)) {
            uint32_t s = state_.load(std::memory_order_relaxed);
            if (__builtin_expect((s & kWriterActive) == 0u && s < kReaderMask, 1)) {
                if (__builtin_expect(
                        state_.compare_exchange_weak(s, s + 1u, std::memory_order_acquire, std::memory_order_relaxed),
                        1))
                    return;
            }
        }
        lock_shared_slow();
    }
    void unlock_shared() noexcept { state_.fetch_sub(1u, std::memory_order_release); }

  private:
    static constexpr uint32_t kReaderMask = 0x7FFF'FFFFu;
    static constexpr uint32_t kWriterActive = 0x8000'0000u;

    static void cpu_relax(uint32_t& spins) noexcept {
        if (spins < 64u) {
            ++spins;
#if defined(__x86_64__)
            _mm_pause();
#endif
        } else {
            spins = 0;
            std::this_thread::yield();
        }
    }

    __attribute__((noinline)) void lock_slow() noexcept {
        waiting_writers_.fetch_add(1u, std::memory_order_relaxed);
        uint32_t spins = 0;
        for (;;) {
            uint32_t expected = 0u;
            if (state_.load(std::memory_order_relaxed) == 0u &&
                state_.compare_exchange_weak(expected, kWriterActive, std::memory_order_acquire,
                                             std::memory_order_relaxed)) {
                waiting_writers_.fetch_sub(1u, std::memory_order_relaxed);
                return;
            }
            cpu_relax(spins);
        }
    }

    __attribute__((noinline)) void lock_shared_slow() noexcept {
        uint32_t spins = 0;
        for (;;) {
            if (waiting_writers_.load(std::memory_order_relaxed) == 0u) {
                uint32_t s = state_.load(std::memory_order_relaxed);
                if ((s & kWriterActive) == 0u && s < kReaderMask) {
                    if (state_.compare_exchange_weak(s, s + 1u, std::memory_order_acquire, std::memory_order_relaxed))
                        return;
                }
            }
            cpu_relax(spins);
        }
    }

    std::atomic<uint32_t> state_{0};
    std::atomic<uint32_t> waiting_writers_{0};
};

// Cache-friendly augmented B+Tree interval index over half-open address ranges [lo, hi) keyed uniquely by
// (lo, Key2), carrying one 64-bit `Extra` payload per entry (e.g. `created_unmap_seq` for per-shard slot data spans,
// or cached `BufferViewCacheKey` hash for `NativeBufferView*`). 64-entry contiguous SoA leaves keep height <= 2 per
// `BufferSlotShard` (<= 3 globally at 250k views) and support single-pass `extract_overlap_sorted()` in place with zero
// per-item top-down re-searches or rotations.
template <typename Key2, typename Extra = uint64_t> class BufferIntervalBTree {
  public:
    static constexpr uint32_t kLeafCap = 64;
    static constexpr uint32_t kInternalCap = 32;

    BufferIntervalBTree() = default;
    ~BufferIntervalBTree() { destroy_all(); }
    BufferIntervalBTree(const BufferIntervalBTree&) = delete;
    BufferIntervalBTree& operator=(const BufferIntervalBTree&) = delete;

    bool empty() const noexcept { return count_ == 0u; }
    size_t size() const noexcept { return count_; }
    uint64_t min_lo() const noexcept { return root_ ? root_->min_lo : UINT64_MAX; }
    uint64_t max_hi() const noexcept { return root_ ? root_->max_hi : 0ull; }

    void clear() noexcept {
        if (root_) {
            recycle_subtree(root_);
            root_ = nullptr;
        }
        count_ = 0u;
        release_free_lists();
    }

    void insert_interval(uint64_t lo, uint64_t hi, Key2 val, Extra extra) {
        if (!root_) {
            LeafNode* lf = alloc_leaf();
            lf->lo[0] = lo;
            lf->hi[0] = hi;
            lf->val[0] = val;
            lf->extra[0] = extra;
            lf->count = 1u;
            lf->min_lo = lo;
            lf->min_val = val;
            lf->max_hi = hi;
            root_ = lf;
            count_ = 1u;
            return;
        }

        InternalNode* path[16];
        uint32_t child_idx[16];
        int depth = 0;
        NodeBase* cur = root_;
        while (!cur->is_leaf) {
            auto* in = static_cast<InternalNode*>(cur);
            const uint32_t c = find_child(in, lo, val);
            path[depth] = in;
            child_idx[depth] = c;
            ++depth;
            cur = in->child[c];
        }

        auto* lf = static_cast<LeafNode*>(cur);
        const uint32_t pos = lower_bound_leaf(lf, lo, val);
        if (pos < lf->count && lf->lo[pos] == lo && lf->val[pos] == val) {
            lf->hi[pos] = hi;
            lf->extra[pos] = extra;
            leaf_refresh(lf);
            propagate_up(path, child_idx, depth);
            return;
        }

        ++count_;
        if (lf->count < kLeafCap) {
            const uint32_t tail = lf->count - pos;
            if (tail > 0u) {
                std::memmove(lf->lo + pos + 1u, lf->lo + pos, size_t(tail) * sizeof(uint64_t));
                std::memmove(lf->hi + pos + 1u, lf->hi + pos, size_t(tail) * sizeof(uint64_t));
                std::memmove(lf->val + pos + 1u, lf->val + pos, size_t(tail) * sizeof(Key2));
                std::memmove(lf->extra + pos + 1u, lf->extra + pos, size_t(tail) * sizeof(Extra));
            }
            lf->lo[pos] = lo;
            lf->hi[pos] = hi;
            lf->val[pos] = val;
            lf->extra[pos] = extra;
            ++lf->count;
            leaf_refresh(lf);
            propagate_up(path, child_idx, depth);
            return;
        }

        // Split full leaf (64 + 1 -> 32 left, 33 right).
        LeafNode* right = alloc_leaf();
        constexpr uint32_t kLeftN = kLeafCap / 2u;
        constexpr uint32_t kRightN = (kLeafCap + 1u) - kLeftN;
        uint64_t tmp_lo[kLeafCap + 1u];
        uint64_t tmp_hi[kLeafCap + 1u];
        Key2 tmp_val[kLeafCap + 1u];
        Extra tmp_extra[kLeafCap + 1u];
        if (pos > 0u) {
            std::memcpy(tmp_lo, lf->lo, size_t(pos) * sizeof(uint64_t));
            std::memcpy(tmp_hi, lf->hi, size_t(pos) * sizeof(uint64_t));
            std::memcpy(tmp_val, lf->val, size_t(pos) * sizeof(Key2));
            std::memcpy(tmp_extra, lf->extra, size_t(pos) * sizeof(Extra));
        }
        tmp_lo[pos] = lo;
        tmp_hi[pos] = hi;
        tmp_val[pos] = val;
        tmp_extra[pos] = extra;
        if (pos < kLeafCap) {
            const size_t tail = size_t(kLeafCap - pos);
            std::memcpy(tmp_lo + pos + 1u, lf->lo + pos, tail * sizeof(uint64_t));
            std::memcpy(tmp_hi + pos + 1u, lf->hi + pos, tail * sizeof(uint64_t));
            std::memcpy(tmp_val + pos + 1u, lf->val + pos, tail * sizeof(Key2));
            std::memcpy(tmp_extra + pos + 1u, lf->extra + pos, tail * sizeof(Extra));
        }
        std::memcpy(lf->lo, tmp_lo, size_t(kLeftN) * sizeof(uint64_t));
        std::memcpy(lf->hi, tmp_hi, size_t(kLeftN) * sizeof(uint64_t));
        std::memcpy(lf->val, tmp_val, size_t(kLeftN) * sizeof(Key2));
        std::memcpy(lf->extra, tmp_extra, size_t(kLeftN) * sizeof(Extra));
        lf->count = kLeftN;
        leaf_refresh(lf);
        std::memcpy(right->lo, tmp_lo + kLeftN, size_t(kRightN) * sizeof(uint64_t));
        std::memcpy(right->hi, tmp_hi + kLeftN, size_t(kRightN) * sizeof(uint64_t));
        std::memcpy(right->val, tmp_val + kLeftN, size_t(kRightN) * sizeof(Key2));
        std::memcpy(right->extra, tmp_extra + kLeftN, size_t(kRightN) * sizeof(Extra));
        right->count = kRightN;
        leaf_refresh(right);

        NodeBase* split_right = right;
        while (depth > 0) {
            --depth;
            InternalNode* in = path[depth];
            const uint32_t c = child_idx[depth];
            sync_child_slot(in, c);
            if (!split_right) {
                internal_refresh(in);
                continue;
            }
            const uint32_t ins = c + 1u;
            if (in->count < kInternalCap) {
                const uint32_t tail = in->count - ins;
                if (tail > 0u) {
                    std::memmove(in->child_min_lo + ins + 1u, in->child_min_lo + ins, size_t(tail) * sizeof(uint64_t));
                    std::memmove(in->child_min_val + ins + 1u, in->child_min_val + ins, size_t(tail) * sizeof(Key2));
                    std::memmove(in->child_max_hi + ins + 1u, in->child_max_hi + ins, size_t(tail) * sizeof(uint64_t));
                    std::memmove(in->child + ins + 1u, in->child + ins, size_t(tail) * sizeof(NodeBase*));
                }
                in->child[ins] = split_right;
                sync_child_slot(in, ins);
                ++in->count;
                internal_refresh(in);
                split_right = nullptr;
            } else {
                InternalNode* rin = alloc_internal();
                NodeBase* tmp_ch[kInternalCap + 1u];
                for (uint32_t i = 0; i < ins; ++i)
                    tmp_ch[i] = in->child[i];
                tmp_ch[ins] = split_right;
                for (uint32_t i = ins; i < kInternalCap; ++i)
                    tmp_ch[i + 1u] = in->child[i];
                constexpr uint32_t kInLeft = kInternalCap / 2u;
                constexpr uint32_t kInRight = (kInternalCap + 1u) - kInLeft;
                in->count = kInLeft;
                for (uint32_t i = 0; i < kInLeft; ++i) {
                    in->child[i] = tmp_ch[i];
                    sync_child_slot(in, i);
                }
                internal_refresh(in);
                rin->count = kInRight;
                for (uint32_t i = 0; i < kInRight; ++i) {
                    rin->child[i] = tmp_ch[kInLeft + i];
                    sync_child_slot(rin, i);
                }
                internal_refresh(rin);
                split_right = rin;
            }
        }
        if (split_right) {
            InternalNode* nr = alloc_internal();
            nr->count = 2u;
            nr->child[0] = root_;
            nr->child[1] = split_right;
            sync_child_slot(nr, 0u);
            sync_child_slot(nr, 1u);
            internal_refresh(nr);
            root_ = nr;
        }
    }

    bool erase(uint64_t lo, Key2 val) noexcept {
        if (!root_)
            return false;
        InternalNode* path[16];
        uint32_t child_idx[16];
        int depth = 0;
        NodeBase* cur = root_;
        while (!cur->is_leaf) {
            auto* in = static_cast<InternalNode*>(cur);
            const uint32_t c = find_child(in, lo, val);
            path[depth] = in;
            child_idx[depth] = c;
            ++depth;
            cur = in->child[c];
        }
        auto* lf = static_cast<LeafNode*>(cur);
        const uint32_t pos = lower_bound_leaf(lf, lo, val);
        if (pos >= lf->count || lf->lo[pos] != lo || lf->val[pos] != val)
            return false;
        const uint32_t tail = lf->count - pos - 1u;
        if (tail > 0u) {
            std::memmove(lf->lo + pos, lf->lo + pos + 1u, size_t(tail) * sizeof(uint64_t));
            std::memmove(lf->hi + pos, lf->hi + pos + 1u, size_t(tail) * sizeof(uint64_t));
            std::memmove(lf->val + pos, lf->val + pos + 1u, size_t(tail) * sizeof(Key2));
            std::memmove(lf->extra + pos, lf->extra + pos + 1u, size_t(tail) * sizeof(Extra));
        }
        --lf->count;
        --count_;
        if (lf->count > 0u) {
            leaf_refresh(lf);
            propagate_up(path, child_idx, depth);
            return true;
        }
        free_leaf(lf);
        bool child_removed = true;
        while (depth > 0) {
            --depth;
            InternalNode* in = path[depth];
            const uint32_t c = child_idx[depth];
            if (child_removed) {
                const uint32_t tail_c = in->count - c - 1u;
                if (tail_c > 0u) {
                    std::memmove(in->child_min_lo + c, in->child_min_lo + c + 1u, size_t(tail_c) * sizeof(uint64_t));
                    std::memmove(in->child_min_val + c, in->child_min_val + c + 1u, size_t(tail_c) * sizeof(Key2));
                    std::memmove(in->child_max_hi + c, in->child_max_hi + c + 1u, size_t(tail_c) * sizeof(uint64_t));
                    std::memmove(in->child + c, in->child + c + 1u, size_t(tail_c) * sizeof(NodeBase*));
                }
                --in->count;
                if (in->count == 0u) {
                    free_internal(in);
                    continue;
                }
                child_removed = false;
                internal_refresh(in);
            } else {
                sync_child_slot(in, c);
                internal_refresh(in);
            }
        }
        if (child_removed) {
            root_ = nullptr;
            return true;
        }
        collapse_single_child_root();
        return true;
    }

    template <typename Span, typename GetLo, typename GetHi, typename Pred>
    bool has_overlap_sorted(const Span* spans, size_t count, GetLo&& get_lo, GetHi&& get_hi,
                            Pred&& pred) const noexcept {
        if (!root_ || !spans || count == 0u)
            return false;
        if (get_hi(spans[count - 1u]) <= root_->min_lo || get_lo(spans[0]) >= root_->max_hi)
            return false;
        return has_overlap_node(root_, spans, 0u, count, get_lo, get_hi, pred);
    }

    template <typename Span, typename GetLo, typename GetHi, typename Pred, typename Fn>
    void extract_overlap_sorted_if(const Span* spans, size_t count, GetLo&& get_lo, GetHi&& get_hi, Pred&& pred,
                                   Fn&& on_evicted) noexcept {
        if (!root_ || !spans || count == 0u)
            return;
        if (get_hi(spans[count - 1u]) <= root_->min_lo || get_lo(spans[0]) >= root_->max_hi)
            return;
        if (!extract_node_if(root_, spans, 0u, count, get_lo, get_hi, pred, on_evicted)) {
            root_ = nullptr;
            return;
        }
        collapse_single_child_root();
    }

    template <typename Span, typename GetLo, typename GetHi, typename Fn>
    void extract_overlap_sorted(const Span* spans, size_t count, GetLo&& get_lo, GetHi&& get_hi,
                                Fn&& on_evicted) noexcept {
        if (!root_ || !spans || count == 0u)
            return;
        if (get_hi(spans[count - 1u]) <= root_->min_lo || get_lo(spans[0]) >= root_->max_hi)
            return;
        if (!extract_node_all(root_, spans, 0u, count, get_lo, get_hi, on_evicted)) {
            root_ = nullptr;
            return;
        }
        collapse_single_child_root();
    }

    template <typename Fn> void for_each(Fn&& fn) const {
        if (!root_)
            return;
        const NodeBase* stk[16];
        uint32_t idx[16];
        int sp = 0;
        stk[sp] = root_;
        idx[sp] = 0u;
        ++sp;
        while (sp > 0) {
            const NodeBase* n = stk[sp - 1];
            if (n->is_leaf) {
                --sp;
                const auto* lf = static_cast<const LeafNode*>(n);
                for (uint32_t i = 0; i < lf->count; ++i)
                    fn(lf->val[i]);
            } else {
                const auto* in = static_cast<const InternalNode*>(n);
                const uint32_t c = idx[sp - 1]++;
                if (c < in->count) {
                    stk[sp] = in->child[c];
                    idx[sp] = 0u;
                    ++sp;
                } else {
                    --sp;
                }
            }
        }
    }

  private:
    struct NodeBase {
        uint64_t min_lo = 0;
        Key2 min_val{};
        uint64_t max_hi = 0;
        uint32_t count = 0;
        bool is_leaf = false;
    };

    struct LeafNode final : NodeBase {
        uint64_t lo[kLeafCap];
        uint64_t hi[kLeafCap];
        Key2 val[kLeafCap];
        Extra extra[kLeafCap];
        LeafNode* free_next = nullptr;
    };

    struct InternalNode final : NodeBase {
        uint64_t child_min_lo[kInternalCap];
        Key2 child_min_val[kInternalCap];
        uint64_t child_max_hi[kInternalCap];
        NodeBase* child[kInternalCap];
        InternalNode* free_next = nullptr;
    };

    NodeBase* root_ = nullptr;
    size_t count_ = 0;
    LeafNode* free_leaf_ = nullptr;
    InternalNode* free_internal_ = nullptr;

    static int cmp_key(uint64_t a_lo, Key2 a_val, uint64_t b_lo, Key2 b_val) noexcept {
        if (a_lo != b_lo)
            return a_lo < b_lo ? -1 : 1;
        std::less<Key2> less{};
        if (less(a_val, b_val))
            return -1;
        if (less(b_val, a_val))
            return 1;
        return 0;
    }

    static uint32_t find_child(const InternalNode* in, uint64_t lo, Key2 val) noexcept {
        uint32_t l = 1u;
        uint32_t r = in->count;
        while (l < r) {
            const uint32_t m = l + ((r - l) >> 1);
            if (cmp_key(in->child_min_lo[m], in->child_min_val[m], lo, val) <= 0)
                l = m + 1u;
            else
                r = m;
        }
        return l - 1u;
    }

    static uint32_t lower_bound_leaf(const LeafNode* lf, uint64_t lo, Key2 val) noexcept {
        uint32_t l = 0u;
        uint32_t r = lf->count;
        while (l < r) {
            const uint32_t m = l + ((r - l) >> 1);
            if (cmp_key(lf->lo[m], lf->val[m], lo, val) < 0)
                l = m + 1u;
            else
                r = m;
        }
        return l;
    }

    static void leaf_refresh(LeafNode* lf) noexcept {
        lf->min_lo = lf->lo[0];
        lf->min_val = lf->val[0];
        uint64_t m = lf->hi[0];
        for (uint32_t i = 1u; i < lf->count; ++i) {
            if (lf->hi[i] > m)
                m = lf->hi[i];
        }
        lf->max_hi = m;
    }

    static void sync_child_slot(InternalNode* in, uint32_t c) noexcept {
        const NodeBase* ch = in->child[c];
        in->child_min_lo[c] = ch->min_lo;
        in->child_min_val[c] = ch->min_val;
        in->child_max_hi[c] = ch->max_hi;
    }

    static void internal_refresh(InternalNode* in) noexcept {
        in->min_lo = in->child_min_lo[0];
        in->min_val = in->child_min_val[0];
        uint64_t m = in->child_max_hi[0];
        for (uint32_t i = 1u; i < in->count; ++i) {
            if (in->child_max_hi[i] > m)
                m = in->child_max_hi[i];
        }
        in->max_hi = m;
    }

    static void propagate_up(InternalNode* const* path, const uint32_t* child_idx, int depth) noexcept {
        while (depth > 0) {
            --depth;
            InternalNode* in = path[depth];
            const uint32_t c = child_idx[depth];
            const NodeBase* ch = in->child[c];
            if (in->child_min_lo[c] == ch->min_lo && in->child_min_val[c] == ch->min_val &&
                in->child_max_hi[c] == ch->max_hi) {
                break;
            }
            sync_child_slot(in, c);
            internal_refresh(in);
        }
    }

    void collapse_single_child_root() noexcept {
        while (root_ && !root_->is_leaf && root_->count == 1u) {
            auto* old = static_cast<InternalNode*>(root_);
            root_ = old->child[0];
            free_internal(old);
        }
    }

    void compact_adjacent_children(InternalNode* in) noexcept {
        if (in->count < 2u)
            return;
        const bool children_are_leaves = in->child[0]->is_leaf;
        uint32_t out = 0u;
        for (uint32_t i = 1u; i < in->count; ++i) {
            NodeBase* a = in->child[out];
            NodeBase* b = in->child[i];
            if (children_are_leaves) {
                if (a->count + b->count <= kLeafCap / 2u) {
                    auto* la = static_cast<LeafNode*>(a);
                    auto* lb = static_cast<LeafNode*>(b);
                    std::memcpy(la->lo + la->count, lb->lo, size_t(lb->count) * sizeof(uint64_t));
                    std::memcpy(la->hi + la->count, lb->hi, size_t(lb->count) * sizeof(uint64_t));
                    std::memcpy(la->val + la->count, lb->val, size_t(lb->count) * sizeof(Key2));
                    std::memcpy(la->extra + la->count, lb->extra, size_t(lb->count) * sizeof(Extra));
                    la->count += lb->count;
                    if (lb->max_hi > la->max_hi)
                        la->max_hi = lb->max_hi;
                    sync_child_slot(in, out);
                    free_leaf(lb);
                    continue;
                }
            } else {
                if (a->count + b->count <= kInternalCap / 2u) {
                    auto* ia = static_cast<InternalNode*>(a);
                    auto* ib = static_cast<InternalNode*>(b);
                    std::memcpy(ia->child_min_lo + ia->count, ib->child_min_lo, size_t(ib->count) * sizeof(uint64_t));
                    std::memcpy(ia->child_min_val + ia->count, ib->child_min_val, size_t(ib->count) * sizeof(Key2));
                    std::memcpy(ia->child_max_hi + ia->count, ib->child_max_hi, size_t(ib->count) * sizeof(uint64_t));
                    std::memcpy(ia->child + ia->count, ib->child, size_t(ib->count) * sizeof(NodeBase*));
                    ia->count += ib->count;
                    if (ib->max_hi > ia->max_hi)
                        ia->max_hi = ib->max_hi;
                    sync_child_slot(in, out);
                    free_internal(ib);
                    continue;
                }
            }
            ++out;
            if (out != i) {
                in->child[out] = b;
                in->child_min_lo[out] = in->child_min_lo[i];
                in->child_min_val[out] = in->child_min_val[i];
                in->child_max_hi[out] = in->child_max_hi[i];
            }
        }
        in->count = out + 1u;
    }

    template <typename Span, typename GetHi>
    static size_t first_hi_gt(const Span* spans, size_t lo, size_t hi, uint64_t x, GetHi&& get_hi) noexcept {
        if (lo < hi && get_hi(spans[lo]) > x)
            return lo;
        while (lo < hi) {
            const size_t mid = lo + ((hi - lo) >> 1);
            if (get_hi(spans[mid]) <= x)
                lo = mid + 1u;
            else
                hi = mid;
        }
        return lo;
    }

    template <typename Span, typename GetLo>
    static size_t first_lo_ge(const Span* spans, size_t lo, size_t hi, uint64_t x, GetLo&& get_lo) noexcept {
        if (lo < hi && get_lo(spans[hi - 1u]) < x)
            return hi;
        while (lo < hi) {
            const size_t mid = lo + ((hi - lo) >> 1);
            if (get_lo(spans[mid]) < x)
                lo = mid + 1u;
            else
                hi = mid;
        }
        return lo;
    }

    template <typename Span, typename GetLo, typename GetHi, typename Pred>
    bool has_overlap_node(const NodeBase* node, const Span* spans, size_t b, size_t e, GetLo&& get_lo, GetHi&& get_hi,
                          Pred&& pred) const noexcept {
        b = first_hi_gt(spans, b, e, node->min_lo, get_hi);
        if (b >= e)
            return false;
        e = first_lo_ge(spans, b, e, node->max_hi, get_lo);
        if (b >= e)
            return false;
        if (node->is_leaf) {
            const auto* lf = static_cast<const LeafNode*>(node);
            const uint32_t n = lf->count;
            if (b + 1u == e) {
                const uint64_t s_lo = get_lo(spans[b]);
                const uint64_t s_hi = get_hi(spans[b]);
                for (uint32_t i = 0; i < n; ++i) {
                    const uint64_t l = lf->lo[i];
                    if (l >= s_hi)
                        break;
                    if (lf->hi[i] > s_lo && pred(b, l, lf->hi[i], lf->extra[i]))
                        return true;
                }
                return false;
            }
            size_t si = b;
            const uint64_t max_span_hi = get_hi(spans[e - 1u]);
            for (uint32_t i = 0; i < n; ++i) {
                const uint64_t l = lf->lo[i];
                if (l >= max_span_hi)
                    break;
                const uint64_t h = lf->hi[i];
                while (si < e && get_hi(spans[si]) <= l)
                    ++si;
                for (size_t k = si; k < e && get_lo(spans[k]) < h; ++k) {
                    if (pred(k, l, h, lf->extra[i]))
                        return true;
                }
            }
            return false;
        }
        const auto* in = static_cast<const InternalNode*>(node);
        size_t cb = b;
        const uint32_t n = in->count;
        for (uint32_t i = 0; i < n; ++i) {
            if (cb < e && get_hi(spans[cb]) <= in->child_min_lo[i])
                cb = first_hi_gt(spans, cb + 1u, e, in->child_min_lo[i], get_hi);
            if (cb >= e)
                break;
            if (get_lo(spans[cb]) < in->child_max_hi[i] &&
                has_overlap_node(in->child[i], spans, cb, e, get_lo, get_hi, pred)) {
                return true;
            }
        }
        return false;
    }

    template <typename Span, typename GetLo, typename GetHi, typename Pred, typename Fn>
    bool extract_node_if(NodeBase* node, const Span* spans, size_t b, size_t e, GetLo&& get_lo, GetHi&& get_hi,
                         Pred&& pred, Fn&& on_evicted) noexcept {
        b = first_hi_gt(spans, b, e, node->min_lo, get_hi);
        if (b >= e)
            return true;
        e = first_lo_ge(spans, b, e, node->max_hi, get_lo);
        if (b >= e)
            return true;
        if (node->is_leaf) {
            auto* lf = static_cast<LeafNode*>(node);
            size_t si = b;
            uint32_t write = 0u;
            const uint32_t n = lf->count;
            for (uint32_t i = 0; i < n; ++i) {
                const uint64_t l = lf->lo[i];
                const uint64_t h = lf->hi[i];
                while (si < e && get_hi(spans[si]) <= l)
                    ++si;
                bool hit = false;
                for (size_t k = si; k < e && get_lo(spans[k]) < h; ++k) {
                    if (pred(k, l, h, lf->extra[i])) {
                        hit = true;
                        break;
                    }
                }
                if (hit) {
                    on_evicted(lf->val[i], lf->extra[i]);
                    --count_;
                } else {
                    if (write != i) {
                        lf->lo[write] = l;
                        lf->hi[write] = h;
                        lf->val[write] = lf->val[i];
                        lf->extra[write] = lf->extra[i];
                    }
                    ++write;
                }
            }
            if (write == 0u) {
                free_leaf(lf);
                return false;
            }
            if (write != n) {
                lf->count = write;
                leaf_refresh(lf);
            }
            return true;
        }
        auto* in = static_cast<InternalNode*>(node);
        size_t cb = b;
        uint32_t write = 0u;
        bool changed = false;
        const uint32_t n = in->count;
        for (uint32_t i = 0; i < n; ++i) {
            if (cb < e && get_hi(spans[cb]) <= in->child_min_lo[i])
                cb = first_hi_gt(spans, cb + 1u, e, in->child_min_lo[i], get_hi);
            NodeBase* ch = in->child[i];
            bool alive = true;
            if (cb < e && get_lo(spans[cb]) < in->child_max_hi[i]) {
                alive = extract_node_if(ch, spans, cb, e, get_lo, get_hi, pred, on_evicted);
                changed = true;
            }
            if (alive) {
                if (write != i)
                    in->child[write] = ch;
                sync_child_slot(in, write);
                ++write;
            }
        }
        if (write == 0u) {
            free_internal(in);
            return false;
        }
        in->count = write;
        if (changed) {
            if (in->count > 1u)
                compact_adjacent_children(in);
            internal_refresh(in);
        }
        return true;
    }

    template <typename Span, typename GetLo, typename GetHi, typename Fn>
    bool extract_node_all(NodeBase* node, const Span* spans, size_t b, size_t e, GetLo&& get_lo, GetHi&& get_hi,
                          Fn&& on_evicted) noexcept {
        b = first_hi_gt(spans, b, e, node->min_lo, get_hi);
        if (b >= e)
            return true;
        e = first_lo_ge(spans, b, e, node->max_hi, get_lo);
        if (b >= e)
            return true;
        if (node->is_leaf) {
            auto* lf = static_cast<LeafNode*>(node);
            size_t si = b;
            uint32_t write = 0u;
            const uint32_t n = lf->count;
            for (uint32_t i = 0; i < n; ++i) {
                const uint64_t l = lf->lo[i];
                const uint64_t h = lf->hi[i];
                while (si < e && get_hi(spans[si]) <= l)
                    ++si;
                if (si < e && get_lo(spans[si]) < h) {
                    on_evicted(lf->val[i], lf->extra[i]);
                    --count_;
                } else {
                    if (write != i) {
                        lf->lo[write] = l;
                        lf->hi[write] = h;
                        lf->val[write] = lf->val[i];
                        lf->extra[write] = lf->extra[i];
                    }
                    ++write;
                }
            }
            if (write == 0u) {
                free_leaf(lf);
                return false;
            }
            if (write != n) {
                lf->count = write;
                leaf_refresh(lf);
            }
            return true;
        }
        auto* in = static_cast<InternalNode*>(node);
        size_t cb = b;
        uint32_t write = 0u;
        bool changed = false;
        const uint32_t n = in->count;
        for (uint32_t i = 0; i < n; ++i) {
            if (cb < e && get_hi(spans[cb]) <= in->child_min_lo[i])
                cb = first_hi_gt(spans, cb + 1u, e, in->child_min_lo[i], get_hi);
            NodeBase* ch = in->child[i];
            bool alive = true;
            if (cb < e && get_lo(spans[cb]) < in->child_max_hi[i]) {
                alive = extract_node_all(ch, spans, cb, e, get_lo, get_hi, on_evicted);
                changed = true;
            }
            if (alive) {
                if (write != i)
                    in->child[write] = ch;
                sync_child_slot(in, write);
                ++write;
            }
        }
        if (write == 0u) {
            free_internal(in);
            return false;
        }
        in->count = write;
        if (changed) {
            if (in->count > 1u)
                compact_adjacent_children(in);
            internal_refresh(in);
        }
        return true;
    }

    LeafNode* alloc_leaf() {
        LeafNode* lf = free_leaf_;
        if (lf) {
            free_leaf_ = lf->free_next;
        } else {
            lf = new LeafNode{};
        }
        lf->count = 0u;
        lf->is_leaf = true;
        lf->free_next = nullptr;
        return lf;
    }

    void free_leaf(LeafNode* lf) noexcept {
        lf->free_next = free_leaf_;
        free_leaf_ = lf;
    }

    InternalNode* alloc_internal() {
        InternalNode* in = free_internal_;
        if (in) {
            free_internal_ = in->free_next;
        } else {
            in = new InternalNode{};
        }
        in->count = 0u;
        in->is_leaf = false;
        in->free_next = nullptr;
        return in;
    }

    void free_internal(InternalNode* in) noexcept {
        in->free_next = free_internal_;
        free_internal_ = in;
    }

    void recycle_subtree(NodeBase* n) noexcept {
        if (!n)
            return;
        if (n->is_leaf) {
            free_leaf(static_cast<LeafNode*>(n));
            return;
        }
        auto* in = static_cast<InternalNode*>(n);
        for (uint32_t i = 0; i < in->count; ++i)
            recycle_subtree(in->child[i]);
        free_internal(in);
    }

    void release_free_lists() noexcept {
        while (LeafNode* lf = free_leaf_) {
            free_leaf_ = lf->free_next;
            delete lf;
        }
        while (InternalNode* in = free_internal_) {
            free_internal_ = in->free_next;
            delete in;
        }
    }

    void destroy_all() noexcept {
        if (root_) {
            recycle_subtree(root_);
            root_ = nullptr;
        }
        count_ = 0u;
        release_free_lists();
    }
};

struct alignas(64) BufferSlotShard {
    mutable AdaptiveRwSpinLock mutex;
    FlatBufferSlotIndex index;
    // Per-shard L1d-hot augmented B+Tree indexing non-FrameArena buffer data spans [data_lo, data_hi) -> (dest,
    // data_seq). Guarded directly by `mutex` (zero Level-2/3 data-index locks, zero 16-page fanout, exact O(log N +
    // hits) for any buffer size and any unmap batch size).
    BufferIntervalBTree<uint64_t, uint64_t> data_index;
    std::vector<FlatBufferSlot> flat_entries; // contiguous 32 B entries for bulk copy & dest-heap teardown scans
    std::vector<BufferSlotMeta> metas;        // parallel 1:1 with flat_entries
    std::atomic<uint32_t> count{0};
    // Conservative 64-bit per-slot membership filter (no false negatives; updated under unique_lock, read lock-free).
    // The 256-bit per-stripe filter lives contiguously on `BufferSlotTable::stripe_bloom` (16 KiB total, L1d-resident)
    // so empty-stripe rejections never touch the `BufferSlotShard` cache lines or contend with `mutex`.
    std::atomic<uint64_t> bloom{0};
    // Conservative lock-free dest-VA bounds (no false negatives; updated under unique_lock, read lock-free).
    std::atomic<uint64_t> dest_min{UINT64_MAX};
    std::atomic<uint64_t> dest_max_hi{0};
    // Exact O(1)-maintained lock-free data-VA bounds mirrored from `data_index.min_lo()` / `max_hi()`.
    std::atomic<uint64_t> data_min{UINT64_MAX};
    std::atomic<uint64_t> data_max_hi{0};
    std::atomic<uint64_t> written{0};
    std::atomic<uint64_t> copied{0};
    std::atomic<uint64_t> cleared{0};
    uint32_t stale_erases = 0; // guarded by unique_lock(mutex); amortizes bloom/dest-VA filter rebuilds

    void sync_data_bounds_locked() noexcept {
        const uint64_t lo = data_index.min_lo();
        const uint64_t hi = data_index.max_hi();
        if (data_min.load(std::memory_order_relaxed) != lo)
            data_min.store(lo, std::memory_order_release);
        if (data_max_hi.load(std::memory_order_relaxed) != hi)
            data_max_hi.store(hi, std::memory_order_release);
    }
};

struct BufferSlotTable {
    static constexpr size_t kStripeBloomWords = 4;
    static constexpr size_t kWriterStripes = 32;
    // Cache-line-isolated (256 x 64 B = 16 KiB, L1d-resident) per-stripe bloom filter separated from `shards[]`
    // so `copy_buffer_slots` / `clear_buffer_slot` / `lookup_buffer_slot` reject empty stripes in 1 L1 load
    // with zero cross-shard false sharing and zero contention with `shard.mutex` / `shard.written`.
    struct alignas(64) StripeBloomLine {
        std::atomic<uint64_t> words[kStripeBloomWords]{};
    };
    struct alignas(64) WriterStripe {
        std::atomic<uint32_t> active{0};
    };
    StripeBloomLine stripe_bloom[kBufferSlotShards]{};
    BufferSlotShard shards[kBufferSlotShards];
    WriterStripe active_writers[kWriterStripes]{};
    // Exact non-modulo 64 KiB-coalesced dest-VA interval set for O(1) Phase-1c rejection in
    // `evict_buffer_views_in_index()`. Eliminates modulo-1 GiB chunk-bit false positives on streaming data unmaps
    // while preserving exact coverage for shader-visible, CPU-only, and synthetic descriptor slots.
    struct alignas(64) DestRangeSet {
        static constexpr unsigned kPageShift = 16; // 64 KiB granularity
        static constexpr uint32_t kInlineCap = 64;
        static constexpr uint32_t kMaxSpin = 64;
        struct Range {
            uint64_t begin = 0;
            uint64_t end = 0;
        };
        struct AtomicRange {
            std::atomic<uint64_t> begin{0};
            std::atomic<uint64_t> end{0};
        };

        mutable AdaptiveRwSpinLock mu;
        std::vector<Range> ranges;    // sorted, strictly disjoint, non-touching; guarded by mu
        std::atomic<uint64_t> seq{0}; // even = stable, odd = publishing inline mirror
        std::atomic<uint32_t> count{0};
        std::atomic<bool> has_overflow{false};
        AtomicRange inline_ranges[kInlineCap];

        static void align_span(uint64_t lo, uint64_t hi, uint64_t& out_lo, uint64_t& out_hi) noexcept {
            const uint64_t p0 = lo >> kPageShift;
            const uint64_t p1 = (hi - 1u) >> kPageShift;
            out_lo = p0 << kPageShift;
            constexpr uint64_t kMaxPage = UINT64_MAX >> kPageShift;
            out_hi = (p1 >= kMaxPage) ? UINT64_MAX : ((p1 + 1u) << kPageShift);
        }

        bool contains_aligned_lockfree(uint64_t alo, uint64_t ahi, bool& out_certain) const noexcept {
            out_certain = false;
            if (has_overflow.load(std::memory_order_acquire))
                return false;
            for (uint32_t spin = 0; spin < kMaxSpin; ++spin) {
                const uint64_t s0 = seq.load(std::memory_order_acquire);
                if (s0 & 1u)
                    continue;
                const uint32_t n = count.load(std::memory_order_relaxed);
                if (n > kInlineCap)
                    return false;
                bool found = false;
                for (uint32_t i = 0; i < n; ++i) {
                    const uint64_t b = inline_ranges[i].begin.load(std::memory_order_relaxed);
                    if (b > alo)
                        break;
                    const uint64_t e = inline_ranges[i].end.load(std::memory_order_relaxed);
                    if (ahi <= e) {
                        found = true;
                        break;
                    }
                }
                std::atomic_thread_fence(std::memory_order_acquire);
                if (seq.load(std::memory_order_relaxed) == s0) {
                    out_certain = true;
                    return found;
                }
            }
            return false;
        }

        void add_span(uint64_t lo, uint64_t hi) {
            if (lo >= hi)
                return;
            uint64_t alo = 0, ahi = 0;
            align_span(lo, hi, alo, ahi);
            bool certain = false;
            if (contains_aligned_lockfree(alo, ahi, certain) && certain)
                return;
            if (!certain) {
                // Overflowed (> kInlineCap) or concurrent seqlock publish: probe under shared lock so repeated writes
                // to an already-covered destination range do not serialize on exclusive `mu`.
                std::shared_lock<AdaptiveRwSpinLock> rlk(mu);
                auto it = std::lower_bound(ranges.begin(), ranges.end(), alo,
                                           [](const Range& r, uint64_t v) noexcept { return r.end < v; });
                if (it != ranges.end() && it->begin <= alo && it->end >= ahi)
                    return;
            }
            std::unique_lock<AdaptiveRwSpinLock> lk(mu);
            auto it = std::lower_bound(ranges.begin(), ranges.end(), alo,
                                       [](const Range& r, uint64_t v) noexcept { return r.end < v; });
            if (it != ranges.end() && it->begin <= alo && it->end >= ahi)
                return;
            uint64_t merged_lo = alo;
            uint64_t merged_hi = ahi;
            auto first = it;
            while (it != ranges.end() && it->begin <= merged_hi) {
                if (it->begin < merged_lo)
                    merged_lo = it->begin;
                if (it->end > merged_hi)
                    merged_hi = it->end;
                ++it;
            }
            if (first == it) {
                ranges.insert(first, Range{merged_lo, merged_hi});
            } else {
                first->begin = merged_lo;
                first->end = merged_hi;
                if (std::next(first) != it)
                    ranges.erase(std::next(first), it);
            }
            publish_locked();
        }

        bool overlaps(uint64_t lo, uint64_t hi) const noexcept {
            if (lo >= hi)
                return false;
            if (!has_overflow.load(std::memory_order_acquire)) {
                for (uint32_t spin = 0; spin < kMaxSpin; ++spin) {
                    const uint64_t s0 = seq.load(std::memory_order_acquire);
                    if (s0 & 1u)
                        continue;
                    const uint32_t n = count.load(std::memory_order_relaxed);
                    if (n > kInlineCap)
                        break;
                    bool hit = false;
                    for (uint32_t i = 0; i < n; ++i) {
                        const uint64_t b = inline_ranges[i].begin.load(std::memory_order_relaxed);
                        if (b >= hi)
                            break;
                        const uint64_t e = inline_ranges[i].end.load(std::memory_order_relaxed);
                        if (e > lo) {
                            hit = true;
                            break;
                        }
                    }
                    std::atomic_thread_fence(std::memory_order_acquire);
                    if (seq.load(std::memory_order_relaxed) == s0)
                        return hit;
                }
            }
            std::shared_lock<AdaptiveRwSpinLock> lk(mu);
            auto it = std::lower_bound(ranges.begin(), ranges.end(), lo,
                                       [](const Range& r, uint64_t v) noexcept { return r.end <= v; });
            return it != ranges.end() && it->begin < hi;
        }

        void clear() noexcept {
            std::unique_lock<AdaptiveRwSpinLock> lk(mu);
            ranges.clear();
            publish_locked();
        }

      private:
        void publish_locked() noexcept {
            const uint64_t s = seq.load(std::memory_order_relaxed);
            seq.store(s + 1u, std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_release);
            const uint32_t n = uint32_t(ranges.size());
            if (n <= kInlineCap) {
                for (uint32_t i = 0; i < n; ++i) {
                    inline_ranges[i].begin.store(ranges[i].begin, std::memory_order_relaxed);
                    inline_ranges[i].end.store(ranges[i].end, std::memory_order_relaxed);
                }
                count.store(n, std::memory_order_relaxed);
                has_overflow.store(false, std::memory_order_relaxed);
            } else {
                count.store(n, std::memory_order_relaxed);
                has_overflow.store(true, std::memory_order_relaxed);
            }
            seq.store(s + 2u, std::memory_order_release);
        }
    };
    // Lock-free conservative dest-VA bounds & exact non-modulo 64 KiB dest-VA interval set across all shards so
    // streaming data-VA unmaps skip dest-VA scans in O(1) without modulo-1 GiB false positives.
    alignas(64) std::atomic<uint64_t> global_dest_min{UINT64_MAX};
    std::atomic<uint64_t> global_dest_max_hi{0};
    DestRangeSet dest_ranges;
    // True once any BufferSlotShard holds a FrameArena slot that skipped `data_index` per-page tracking.
    std::atomic<bool> has_unindexed_fa_slots{false};

    static size_t shard_index_from_stripe(uint64_t stripe) noexcept {
        // Splitmix64 finalizer so power-of-2 / arithmetic descriptor-heap strides never alias systematically.
        uint64_t h = stripe;
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ull;
        h ^= h >> 27;
        h *= 0x94d049bb133111ebull;
        h ^= h >> 31;
        return size_t(h & (kBufferSlotShards - 1));
    }
    static size_t shard_index(uint64_t dest) noexcept {
        return shard_index_from_stripe(dest >> kBufferSlotStripeShift);
    }
    // Direct modular bit index (1024 x 1 MiB = 1 GiB wrap) so contiguous VA spans map to contiguous bit ranges
    // and update/test in O(1) word-bitwise operations (<= 16 words even for 512 MiB views, 1 word for < 64 MiB).
    static constexpr size_t chunk_bit_index(uint64_t chunk) noexcept {
        return size_t(chunk & ((kBufferSlotChunkMaskWords * 64u) - 1u));
    }
    static uint64_t bloom_bit(uint64_t dest) noexcept {
        uint64_t h = dest >> 4; // 16-byte granularity (covers both 32B-aligned and +16 unaligned slots)
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 33;
        return uint64_t{1} << (h & 63u);
    }
    static uint32_t stripe_bloom_bit_index(uint64_t stripe) noexcept {
        uint64_t h = (stripe ^ (stripe >> 23)) * 0x9e3779b97f4a7c15ull;
        h ^= h >> 29;
        return uint32_t(h & ((kStripeBloomWords * 64u) - 1u));
    }
    bool test_stripe_bloom_acquire(size_t sid, uint64_t stripe) const noexcept {
        const uint32_t idx = stripe_bloom_bit_index(stripe);
        return (stripe_bloom[sid].words[idx >> 6].load(std::memory_order_acquire) & (uint64_t{1} << (idx & 63u))) != 0;
    }
    void set_stripe_bloom_locked(size_t sid, uint64_t dest) noexcept {
        const uint32_t idx = stripe_bloom_bit_index(dest >> kBufferSlotStripeShift);
        const uint64_t bit = uint64_t{1} << (idx & 63u);
        auto& w = stripe_bloom[sid].words[idx >> 6];
        const uint64_t cur = w.load(std::memory_order_relaxed);
        if ((cur & bit) == 0)
            w.store(cur | bit, std::memory_order_release);
    }
    void clear_stripe_bloom_locked(size_t sid) noexcept {
        for (size_t i = 0; i < kStripeBloomWords; ++i)
            stripe_bloom[sid].words[i].store(0, std::memory_order_release);
    }
    void note_global_dest(uint64_t dest) {
        const uint64_t dhi = dest <= UINT64_MAX - 32ull ? (dest + 32ull) : UINT64_MAX;
        uint64_t cur_min = global_dest_min.load(std::memory_order_relaxed);
        while (dest < cur_min && !global_dest_min.compare_exchange_weak(cur_min, dest, std::memory_order_release,
                                                                        std::memory_order_relaxed)) {
        }
        uint64_t cur_max = global_dest_max_hi.load(std::memory_order_relaxed);
        while (dhi > cur_max && !global_dest_max_hi.compare_exchange_weak(cur_max, dhi, std::memory_order_release,
                                                                          std::memory_order_relaxed)) {
        }
        dest_ranges.add_span(dest, dhi);
    }
    void reset_global_dest_filters() noexcept {
        global_dest_min.store(UINT64_MAX, std::memory_order_release);
        global_dest_max_hi.store(0, std::memory_order_release);
        dest_ranges.clear();
    }
    bool any_active_writer() const noexcept {
        for (size_t i = 0; i < kWriterStripes; ++i)
            if (active_writers[i].active.load(std::memory_order_seq_cst) != 0u)
                return true;
        return false;
    }
    void drain_active_writers() const noexcept {
        for (size_t i = 0; i < kWriterStripes; ++i) {
            uint32_t spins = 0;
            while (active_writers[i].active.load(std::memory_order_seq_cst) != 0u) {
                if (spins < 64u) {
                    ++spins;
#if defined(__x86_64__)
                    _mm_pause();
#endif
                } else {
                    spins = 0;
                    std::this_thread::yield();
                }
            }
        }
    }
    BufferSlotShard& shard_for(uint64_t dest) noexcept { return shards[shard_index(dest)]; }
    const BufferSlotShard& shard_for(uint64_t dest) const noexcept { return shards[shard_index(dest)]; }
    void clear() noexcept {
        for (size_t sid = 0; sid < kBufferSlotShards; ++sid) {
            BufferSlotShard& s = shards[sid];
            std::unique_lock<AdaptiveRwSpinLock> lk(s.mutex);
            s.index.clear();
            s.data_index.clear();
            s.flat_entries.clear();
            s.metas.clear();
            s.bloom.store(0, std::memory_order_release);
            clear_stripe_bloom_locked(sid);
            s.dest_min.store(UINT64_MAX, std::memory_order_release);
            s.dest_max_hi.store(0, std::memory_order_release);
            s.data_min.store(UINT64_MAX, std::memory_order_release);
            s.data_max_hi.store(0, std::memory_order_release);
            s.stale_erases = 0;
            s.count.store(0, std::memory_order_release);
        }
        has_unindexed_fa_slots.store(false, std::memory_order_release);
        reset_global_dest_filters();
    }
};

struct BufferViewPoolSlotTable {
    std::vector<NativeBufferView*> slots; // indexed by slot_index [1..max_slot]; nullptr when slot is free/unmapped
    uint32_t hand = 1;                    // Second-Chance Clock hand cursor in [1..max_slot]
    uint32_t max_slot = 0;                // highest live slot_index (bounds scan on capped/small pools)
};

inline constexpr size_t kBufferViewPoolCount = 4; // 0=SSBO (RO+RW), 1=UTexel, 2=STexel, 3=UBO

inline constexpr size_t buffer_view_pool_index(NativeBufferViewKind kind) noexcept {
    if (kind == DescriptorHeapStore::kUniformBufferViewKind)
        return 3u;
    switch (kind) {
    case NativeBufferViewKind::StorageBufferReadOnly:
    case NativeBufferViewKind::StorageBufferReadWrite:
        return 0u;
    case NativeBufferViewKind::UniformTexelBuffer:
        return 1u;
    case NativeBufferViewKind::StorageTexelBuffer:
        return 2u;
    default:
        return 0u;
    }
}

inline BufferViewCacheKey make_buffer_view_cache_key(const NativeBufferView& v) noexcept {
    BufferViewCacheKey key{};
    key.kind = v.kind;
    key.vk_format = v.vk_format;
    key.guest_va = v.guest_va;
    key.device_address = v.device_address;
    key.byte_size = v.byte_size;
    std::memcpy(key.vsharp, v.vsharp, sizeof key.vsharp);
    return key;
}

struct NativeBufferCounters {
    std::atomic<uint64_t> cache_hits{0}, cache_misses{0}, unmap_evictions{0}, pressure_evictions{0},
        pressure_scan_entries{0}, retired_releases{0};
    std::atomic<uint64_t> miss_multi_span{0}, miss_unaligned{0}, miss_format{0}, miss_capacity{0}, miss_range{0};
};

// 64-shard flat open-addressed cache map for non-direct `NativeBufferView*` entries (pinned persistent SSBO/UBO/texel
// views and transient FrameArena texel/exact-CBV views). Eliminates node-based `std::unordered_map` traversal and lets
// `acquire_native_buffer_view()` serve pinned persistent hits (`native_pin != 0`) under a single shard `shared_lock`
// with ZERO global `nb_.view_mutex` contention.
//
// Concurrency proof for `find_pinned_or_miss()` without `nb_.view_mutex`:
//   - Strict lock order for writers: exclusive `nb_.view_mutex` -> exclusive `shard.mu`.
//   - Every eviction path (`evict_buffer_views_in_index`, `evict_buffer_views_under_pressure_locked`, `shutdown`)
//     acquires exclusive `shard.mu` before removing an entry from `pool_cache` and before dropping its cache ref.
//   - Pressure eviction uses `erase_if_sole_cache_ref()`, which re-checks `v->is_sole_cache_ref()` UNDER exclusive
//     `shard.mu` before erasing. Any reader that held `shared_lock(shard.mu)` before the evictor incremented `refs_`
//     via `try_retain()` before releasing `shard.mu`, so `erase_if_sole_cache_ref()` observes `ref_count() >= 2` and
//     cancels eviction of that victim; any reader arriving after `erase_if_sole_cache_ref()` no longer sees `v`.
//   - Therefore, when `!require_pin` or `v->native_pin != 0`, `try_retain()` under `shared_lock(shard.mu)` is 100%
//     race-free without `nb_.view_mutex`. Callers that require acquiring a new `native_pin` on a currently unpinned
//     entry (`require_pin && v->native_pin == 0`) fall back to `shared_lock(nb_.view_mutex)` so pinning stays atomic
//     with unmap eviction.
struct ShardedBufferViewCacheMap {
    static constexpr size_t kShards = 64;
    static constexpr size_t kHitStripes = 8;

    struct Meta {
        NativeBufferView* second = nullptr; // nullptr = empty slot
        uint64_t hash = 0;                  // cached splitmix-finalized key hash
    };

    struct Iterator {
        Meta* ptr = nullptr;
        size_t shard_idx = 0;
        Meta* operator->() const noexcept { return ptr; }
        Meta& operator*() const noexcept { return *ptr; }
        bool operator==(const Iterator& o) const noexcept { return ptr == o.ptr; }
        bool operator!=(const Iterator& o) const noexcept { return ptr != o.ptr; }
    };

    struct alignas(64) Shard {
        mutable AdaptiveRwSpinLock mu;
        // SoA split: 16 B `meta` (4 slots/cache-line, L1d-hot) separated from 48 B `keys` (touched only on hash match
        // or backward-shift), cutting probe & batch-eviction cache footprint by 4x.
        std::vector<Meta> meta;
        std::vector<BufferViewCacheKey> keys;
        size_t count = 0;
    };

    struct alignas(64) HitStripe {
        std::atomic<uint64_t> hits{0};
    };

    Shard shards[kShards];
    mutable HitStripe hit_stripes_[kHitStripes]{};

    static uint64_t hash_key(const BufferViewCacheKey& k) noexcept {
        uint64_t h = uint64_t(BufferViewCacheKeyHash{}(k));
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ull;
        h ^= h >> 27;
        h *= 0x94d049bb133111ebull;
        h ^= h >> 31;
        return h;
    }

    Iterator end() const noexcept { return Iterator{nullptr, 0}; }

    // Precondition: caller holds `nb_.view_mutex` (shared or exclusive), so no concurrent writer mutates any shard.
    Iterator find(const BufferViewCacheKey& key) noexcept {
        const uint64_t h = hash_key(key);
        const size_t sid = size_t(h & (kShards - 1u));
        Shard& sh = shards[sid];
        const size_t cap = sh.meta.size();
        if (!cap)
            return end();
        const size_t mask = cap - 1u;
        size_t pos = size_t(h >> 6) & mask;
        for (;;) {
            Meta& m = sh.meta[pos];
            if (m.second == nullptr)
                return end();
            if (m.hash == h && sh.keys[pos] == key)
                return Iterator{&m, sid};
            pos = (pos + 1u) & mask;
        }
    }

    // Lock-free-of-`nb_.view_mutex` fast lookup: takes ONLY shard `shared_lock`. Returns a retained view on hit
    // whenever `!require_pin` or the entry is already pinned (`native_pin != 0`), or `nullptr` with
    // `out_found_unpinned = false` on definitive miss (skipping `shared_lock(nb_.view_mutex)` altogether). Sets
    // `out_found_unpinned = true` only when `require_pin` matched a currently unpinned entry and needs
    // `nb_.view_mutex`.
    NativeBufferView* find_pinned_or_miss(const BufferViewCacheKey& key, bool require_pin,
                                          bool& out_found_unpinned) const noexcept {
        out_found_unpinned = false;
        const uint64_t h = hash_key(key);
        const size_t sid = size_t(h & (kShards - 1u));
        const Shard& sh = shards[sid];
        std::shared_lock<AdaptiveRwSpinLock> lk(sh.mu);
        const size_t cap = sh.meta.size();
        if (!cap)
            return nullptr;
        const size_t mask = cap - 1u;
        size_t pos = size_t(h >> 6) & mask;
        for (;;) {
            const Meta& m = sh.meta[pos];
            if (m.second == nullptr)
                return nullptr;
            if (m.hash == h && sh.keys[pos] == key) {
                NativeBufferView* v = m.second;
                if (__builtin_expect(!require_pin || v->native_pin.load(std::memory_order_acquire) != 0u, 1)) {
                    if (v->try_retain()) {
                        v->touch_clock();
                        hit_stripes_[sid & (kHitStripes - 1u)].hits.fetch_add(1, std::memory_order_relaxed);
                        return v;
                    }
                    return nullptr;
                }
                out_found_unpinned = true;
                return nullptr;
            }
            pos = (pos + 1u) & mask;
        }
    }

    // Precondition: caller holds exclusive `nb_.view_mutex`.
    void emplace(const BufferViewCacheKey& key, NativeBufferView* view) {
        if (!view)
            return;
        const uint64_t h = hash_key(key);
        Shard& sh = shards[h & (kShards - 1u)];
        std::unique_lock<AdaptiveRwSpinLock> lk(sh.mu);
        if ((sh.count + 1u) * 2u > sh.meta.size()) {
            const size_t new_cap = sh.meta.empty() ? 16u : sh.meta.size() * 2u;
            const size_t new_mask = new_cap - 1u;
            std::vector<Meta> next_meta(new_cap);
            std::vector<BufferViewCacheKey> next_keys(new_cap);
            const size_t old_cap = sh.meta.size();
            for (size_t i = 0; i < old_cap; ++i) {
                const Meta& old = sh.meta[i];
                if (old.second == nullptr)
                    continue;
                size_t p = size_t(old.hash >> 6) & new_mask;
                while (next_meta[p].second != nullptr)
                    p = (p + 1u) & new_mask;
                next_meta[p] = old;
                next_keys[p] = sh.keys[i];
            }
            sh.meta.swap(next_meta);
            sh.keys.swap(next_keys);
        }
        const size_t mask = sh.meta.size() - 1u;
        size_t pos = size_t(h >> 6) & mask;
        for (;;) {
            Meta& m = sh.meta[pos];
            if (m.second == nullptr) {
                m = {view, h};
                sh.keys[pos] = key;
                ++sh.count;
                return;
            }
            if (m.hash == h && sh.keys[pos] == key) {
                m.second = view;
                return;
            }
            pos = (pos + 1u) & mask;
        }
    }

    // Precondition: caller holds exclusive `nb_.view_mutex`.
    void erase(Iterator it) noexcept { (void)erase_impl(it, /*require_sole_cache_ref=*/false); }

    // Atomically re-checks `is_sole_cache_ref()` under exclusive `shard.mu` before erasing so concurrent sharded
    // readers in `find_pinned_or_miss()` cannot race with pressure eviction.
    bool erase_if_sole_cache_ref(Iterator it) noexcept { return erase_impl(it, /*require_sole_cache_ref=*/true); }

    struct BatchEraseItem {
        uint64_t hash;
        NativeBufferView* view;
    };

    // Precondition: caller holds exclusive `nb_.view_mutex`. Fast single-view erase using precomputed hash.
    void erase_view(NativeBufferView* v, uint64_t h) noexcept {
        if (!v)
            return;
        Shard& sh = shards[size_t(h & (kShards - 1u))];
        std::unique_lock<AdaptiveRwSpinLock> lk(sh.mu);
        erase_view_in_shard_locked(sh, v, h);
    }

    // Precondition: caller holds exclusive `nb_.view_mutex`. Groups erasures by shard (0..63) so each touched shard
    // takes `sh.mu` ONCE and prefetches compact 16 B `meta` slots without touching 48 B `keys` on probes.
    void erase_batch(const BatchEraseItem* items, size_t count) noexcept {
        if (!items || !count)
            return;
        if (count == 1u) {
            erase_view(items[0].view, items[0].hash);
            return;
        }
        uint32_t shard_counts[kShards]{};
        for (size_t i = 0; i < count; ++i)
            ++shard_counts[size_t(items[i].hash & (kShards - 1u))];
        uint32_t offsets[kShards + 1u];
        uint32_t total = 0;
        for (size_t sid = 0; sid < kShards; ++sid) {
            offsets[sid] = total;
            total += shard_counts[sid];
        }
        offsets[kShards] = total;
        static thread_local std::vector<BatchEraseItem> bucketed;
        bucketed.resize(total);
        uint32_t cursors[kShards];
        for (size_t sid = 0; sid < kShards; ++sid)
            cursors[sid] = offsets[sid];
        for (size_t i = 0; i < count; ++i) {
            const size_t sid = size_t(items[i].hash & (kShards - 1u));
            bucketed[cursors[sid]++] = items[i];
        }
        for (size_t sid = 0; sid < kShards; ++sid) {
            const uint32_t b = offsets[sid];
            const uint32_t e = offsets[sid + 1u];
            if (b == e)
                continue;
            Shard& sh = shards[sid];
            std::unique_lock<AdaptiveRwSpinLock> lk(sh.mu);
            const size_t cap = sh.meta.size();
            if (!cap)
                continue;
            const size_t mask = cap - 1u;
            constexpr uint32_t kPrefetchDist = 8u;
            for (uint32_t i = b; i < e; ++i) {
                if (i + kPrefetchDist < e) {
                    const size_t ppos = size_t(bucketed[i + kPrefetchDist].hash >> 6) & mask;
                    __builtin_prefetch(&sh.meta[ppos], 1, 1);
                }
                erase_view_in_shard_locked(sh, bucketed[i].view, bucketed[i].hash);
            }
        }
    }

  private:
    static void erase_slot_at_locked(Shard& sh, size_t cur) noexcept {
        const size_t mask = sh.meta.size() - 1u;
        size_t next = (cur + 1u) & mask;
        while (sh.meta[next].second != nullptr) {
            const size_t home = static_cast<size_t>(sh.meta[next].hash >> 6) & mask;
            if (((cur - home) & mask) < ((next - home) & mask)) {
                sh.meta[cur] = sh.meta[next];
                sh.keys[cur] = sh.keys[next];
                cur = next;
            }
            next = (next + 1u) & mask;
        }
        sh.meta[cur].second = nullptr;
        --sh.count;
    }

    static void erase_view_in_shard_locked(Shard& sh, NativeBufferView* v, uint64_t h) noexcept {
        const size_t cap = sh.meta.size();
        if (!cap)
            return;
        const size_t mask = cap - 1u;
        size_t pos = size_t(h >> 6) & mask;
        for (;;) {
            const Meta& m = sh.meta[pos];
            if (m.second == nullptr)
                return;
            if (m.hash == h && m.second == v) {
                erase_slot_at_locked(sh, pos);
                return;
            }
            pos = (pos + 1u) & mask;
        }
    }

    bool erase_impl(Iterator it, bool require_sole_cache_ref) noexcept {
        if (!it.ptr)
            return false;
        Shard& sh = shards[it.shard_idx];
        std::unique_lock<AdaptiveRwSpinLock> lk(sh.mu);
        const size_t cap = sh.meta.size();
        if (!cap)
            return false;
        size_t cur = static_cast<size_t>(it.ptr - sh.meta.data());
        if (cur >= cap || sh.meta[cur].second == nullptr)
            return false;
        if (require_sole_cache_ref && !sh.meta[cur].second->is_sole_cache_ref())
            return false;
        erase_slot_at_locked(sh, cur);
        return true;
    }

  public:
    void clear() noexcept {
        for (Shard& sh : shards) {
            std::unique_lock<AdaptiveRwSpinLock> lk(sh.mu);
            sh.meta.clear();
            sh.keys.clear();
            sh.count = 0;
        }
    }

    uint64_t total_cache_hits() const noexcept {
        uint64_t sum = 0;
        for (const HitStripe& hs : hit_stripes_)
            sum += hs.hits.load(std::memory_order_relaxed);
        return sum;
    }
};

// Augmented B+Tree interval index for `nb_.view_intervals` storing `(NativeBufferView*, precomputed cache_hash)` so
// bulk unmap eviction never reconstructs/rehashes 48 B `BufferViewCacheKey`s per evicted view.
class BufferViewIntervalIndex {
  public:
    bool empty() const noexcept { return tree_.empty(); }
    size_t size() const noexcept { return tree_.size(); }
    void clear() noexcept { tree_.clear(); }

    void insert(uint64_t lo, uint64_t bytes, NativeBufferView* val, uint64_t cache_hash = 0u) {
        const uint64_t hi = (lo <= UINT64_MAX - bytes) ? (lo + bytes) : UINT64_MAX;
        if (cache_hash == 0u && val != nullptr)
            cache_hash = ShardedBufferViewCacheMap::hash_key(make_buffer_view_cache_key(*val));
        tree_.insert_interval(lo, hi, val, cache_hash);
    }

    bool erase(uint64_t lo, NativeBufferView* val) noexcept { return tree_.erase(lo, val); }

    template <typename Span, typename GetLo, typename GetHi, typename Fn>
    void extract_overlap_sorted(const Span* spans, size_t count, GetLo&& get_lo, GetHi&& get_hi,
                                Fn&& on_evicted) noexcept {
        tree_.extract_overlap_sorted(spans, count, std::forward<GetLo>(get_lo), std::forward<GetHi>(get_hi),
                                     std::forward<Fn>(on_evicted));
    }

    template <typename Fn> void for_each(Fn&& fn) const { tree_.for_each(std::forward<Fn>(fn)); }

  private:
    BufferIntervalBTree<NativeBufferView*, uint64_t> tree_;
};

// Native buffer descriptor views, API slot tracker, and deferred retirement state.
struct NativeBufferState {
    using BufferViewCacheMap = ShardedBufferViewCacheMap;

    static constexpr unsigned kEvictPageShift = 16; // 64 KiB granularity for active-batch bloom
    static constexpr uint64_t kEvictBloomMaxInlinePages = 16;
    static constexpr size_t kEvictBatchBloomWords = 512; // 32,768 bits (4 KiB) covering active-batch 64 KiB pages
    static constexpr uint32_t kEvictBatchBloomMask = uint32_t(kEvictBatchBloomWords * 64u - 1u);
    static uint32_t evict_batch_bloom_bit(uint64_t page_id) noexcept {
        uint64_t h = page_id;
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ull;
        h ^= h >> 27;
        return uint32_t(h) & kEvictBatchBloomMask;
    }

    mutable std::mutex slot_mutex;
    BufferSlotTable slots;
    std::atomic<uint32_t> slot_count{0};
    std::atomic<uint64_t> slot_evict_epoch{0}; // even = idle, odd = range eviction in progress
    // Bounding box [evict_batch_lo, evict_batch_hi) + active-batch 64 KiB-page Bloom filter of the active Step-3 unmap
    // batch, published before `slot_evict_epoch` flips odd so `note_buffer_slot()` for disjoint VAs skips `slot_mutex`.
    std::atomic<uint64_t> evict_batch_lo{0};
    std::atomic<uint64_t> evict_batch_hi{0};
    std::atomic<uint8_t> evict_batch_bloom_valid{0};
    alignas(64) std::atomic<uint64_t> evict_batch_bloom[kEvictBatchBloomWords]{};

    mutable std::shared_mutex view_mutex;
    BufferViewCacheMap view_caches[kBufferViewPoolCount];
    BufferViewPoolSlotTable view_slots[kBufferViewPoolCount];
    BufferViewIntervalIndex view_intervals;
    // Dedicated leaf mutex guarding `deferred_views` and `ready_delete_views` (strict lock order: `view_mutex` ->
    // `retire_mutex`, never reversed, and never held while taking `heaps_` locks or deleting views) so
    // `reap_retired_buffer_views()` and `retire_buffer_view*()` never block on `view_mutex`.
    alignas(64) mutable std::mutex retire_mutex;
    std::deque<std::pair<uint64_t, NativeBufferView*>> deferred_views;
    std::vector<NativeBufferView*> ready_delete_views;
    std::atomic<uint64_t> deferred_min_serial{UINT64_MAX};
    std::atomic<uint32_t> deferred_ready_count{0};
    std::atomic<uint32_t> mapping_gen{1};
    std::atomic<uint32_t> unmap_gen{1};

    mutable std::mutex pipeline_slots_mutex;
    std::unordered_map<const void*, std::vector<DeclaredBufferSlot>> pipeline_slots;
    std::atomic<bool> has_pipeline_slots{false};
    std::atomic<uint64_t> pipeline_slots_gen{1};

    NativeBufferCounters counters;
};

} // namespace host::gfx::vk_detail
