#pragma once

// Canonical physical backing span (VkBuffer allocation or VkImage identity + byte range) used to check
// disjointness for narrow indirect barriers and consecutive ExecuteIndirect coalescing.

#include <cstdint>

namespace host::gfx {

inline constexpr uint64_t kGlobalBacking = 0;
inline constexpr uint64_t kWholeSize = ~uint64_t{0}; // matches VK_WHOLE_SIZE

// Mutually disjoint VkDeviceMemory backing domains:
//   - kDomainNormal: non-aliased Row::Shared / Row::CpuHeap VkBuffer spans (disjoint by VkBuffer + byte range).
//   - kDomainVideoOnlyPool: Row::VideoOnly and committed RT-pool buffers (private VkDeviceMemory; may alias within
//     the pool, but provably disjoint from kDomainNormal and kDomainArenaAlias).
//   - kDomainArenaAlias: streaming arena GPU alias chunks (ArenaHeap VkDeviceMemory; may alias within the arena,
//     but provably disjoint from kDomainNormal and kDomainVideoOnlyPool).
inline constexpr uint8_t kBackingDomainNormal = 0;
inline constexpr uint8_t kBackingDomainVideoOnlyPool = 1;
inline constexpr uint8_t kBackingDomainArenaAlias = 2;

struct BackingSpan {
    uint64_t backing_id = kGlobalBacking; // 0 = unknown/null/global sentinel
    uint64_t offset = 0;
    uint64_t size = kWholeSize; // byte length, or kWholeSize for [offset, UINT64_MAX)
    bool is_image = false;
    bool aliased = false; // placed/aliased memory always triggers conservative fallback
    uint8_t domain = kBackingDomainNormal;

    static constexpr BackingSpan global() noexcept { return BackingSpan{}; }
    static constexpr BackingSpan whole_buffer(uint64_t id, bool aliased = false) noexcept {
        return BackingSpan{id, 0, kWholeSize, false, aliased, kBackingDomainNormal};
    }
    static constexpr BackingSpan buffer(uint64_t id, uint64_t offset, uint64_t size, bool aliased = false) noexcept {
        return BackingSpan{id, offset, size, false, aliased, kBackingDomainNormal};
    }
    static constexpr BackingSpan image(uint64_t id, uint64_t offset = 0, uint64_t size = kWholeSize,
                                       bool aliased = false) noexcept {
        return BackingSpan{id, offset, size, true, aliased, kBackingDomainNormal};
    }
    static constexpr BackingSpan video_only_pool() noexcept {
        return BackingSpan{1, 0, kWholeSize, false, false, kBackingDomainVideoOnlyPool};
    }
    static constexpr BackingSpan arena_alias_pool() noexcept {
        return BackingSpan{1, 0, kWholeSize, false, false, kBackingDomainArenaAlias};
    }

    constexpr bool is_global() const noexcept { return backing_id == kGlobalBacking || aliased; }

    constexpr uint64_t end_offset() const noexcept {
        if (size == kWholeSize || offset > UINT64_MAX - size)
            return UINT64_MAX;
        return offset + size;
    }

    constexpr bool empty_range() const noexcept { return !is_global() && size == 0; }

    constexpr bool overlaps(const BackingSpan& o) const noexcept {
        if (is_global() || o.is_global())
            return true;
        if (domain != o.domain)
            return false;
        if (domain != kBackingDomainNormal)
            return true;
        if (backing_id != o.backing_id)
            return false;
        const uint64_t a_hi = end_offset();
        const uint64_t b_hi = o.end_offset();
        if (offset >= a_hi || o.offset >= b_hi)
            return false;
        return offset < b_hi && o.offset < a_hi;
    }
};
static_assert(sizeof(BackingSpan) == 32);

constexpr bool backing_spans_overlap(const BackingSpan& a, const BackingSpan& b) noexcept {
    return a.overlaps(b);
}

} // namespace host::gfx
