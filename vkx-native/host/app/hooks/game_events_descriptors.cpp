// Descriptor table build, pass raw SRV update, and Range A persistent freelist hooks (game_events.h).

#include "game_events_internal.h"
#include "gfx/memory/range_c_shadow.h"

#include <algorithm>
#include <cstring>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace host::app {

using ge::g_state;

namespace {

// Verified offsets from `gfxCommandContext_BuildDescriptorTable` (0x144d9efd0, read) and
// `gfxComputeContext_BuildDescriptorTable` (0x144eec8e0, read):
//   - Direct:  `cmd_ctx = ctx_off - 0x12780`
//   - Compute: `cmd_ctx = ctx_off - 0x12300`
//   - Both contexts share identical `cmd_ctx`-relative tables:
//       +0x0040  srv_views[2048]        (const uint8_t*; descriptor pointer at view + 0x18)
//       +0x39c0  uav_views[2048]        (const uint8_t*; descriptor pointer at view + 0x18)
//       +0x5540  cbv_buffers[2048]      (const uint8_t*; descriptor pointer at buf  + 0x38)
//       +0x6200  srv_inline_bytes[2048] (uint16_t; nonzero -> clear to 0, call inline SRV thunk)
//       +0x70c0  cbv_inline_bytes[2048] (uint16_t; nonzero -> clear to 0, call inline CBV thunk)
constexpr uint64_t kDescCtxSubOffGfx = 0x12780ull;
constexpr uint64_t kDescCtxSubOffCmp = 0x12300ull;
constexpr uint64_t kDescCtxSrvViewsOff = 0x40ull;
constexpr uint64_t kDescCtxUavViewsOff = 0x39c0ull;
constexpr uint64_t kDescCtxCbvBuffersOff = 0x5540ull;
constexpr uint64_t kDescCtxSrvInlineBytesOff = 0x6200ull;
constexpr uint64_t kDescCtxCbvInlineBytesOff = 0x70c0ull;

using DescInlineUploadThunkFn = uint64_t(__attribute__((ms_abi)) *)(uint64_t cmd_ctx, uint64_t slot, uint64_t cur_ptr,
                                                                    uint64_t inline_bytes);

const uint8_t* const* g_desc_null_srv = nullptr; // 0x1475e7540: const uint8_t*[5]
const uint8_t* const* g_desc_null_uav = nullptr; // 0x1475e7570: const uint8_t*[5]
const uint8_t* const* g_desc_null_cbv = nullptr; // 0x1475e7598: const uint8_t*[1]
DescInlineUploadThunkFn g_desc_gfx_srv_thunk = nullptr;
DescInlineUploadThunkFn g_desc_gfx_cbv_thunk = nullptr;
DescInlineUploadThunkFn g_desc_cmp_srv_thunk = nullptr;
DescInlineUploadThunkFn g_desc_cmp_cbv_thunk = nullptr;

struct DescWrittenMask {
    uint64_t lo;     // slots [0..63]
    uint64_t hi[15]; // slots [64..1023] (uninitialized on stack; zeroed in init() only when n_slots > 64)
    bool has_hi;

    void init(uint16_t n_slots) noexcept {
        lo = 0;
        has_hi = (n_slots > 64u);
        if (__builtin_expect(has_hi, 0)) {
            const size_t hi_words = std::min<size_t>((size_t(n_slots) - 1u) >> 6, 15u);
            std::memset(hi, 0, hi_words * sizeof(uint64_t));
        }
    }

    __attribute__((always_inline)) void mark(uint32_t slot) noexcept {
        if (__builtin_expect(slot < 64u, 1))
            lo |= (1ull << slot);
        else
            hi[(slot >> 6) - 1u] |= (1ull << (slot & 63u));
    }

    __attribute__((always_inline)) bool test(size_t i) const noexcept {
        if (__builtin_expect(i < 64u, 1))
            return (lo & (1ull << i)) != 0;
        if (i < 1024u)
            return (hi[(i >> 6) - 1u] & (1ull << (i & 63u))) != 0;
        return false;
    }
};

#if defined(__x86_64__)
__attribute__((target("avx2"))) void stream_shadow_to_wc_avx2(uint8_t* __restrict__ wc_dst,
                                                              uint8_t* __restrict__ shadow, size_t n_slots,
                                                              const DescWrittenMask& written) noexcept {
    // Strictly ascending 32-byte AVX2 stores so CPU write-combining buffers coalesce pairs of 32-byte descriptors
    // into full 64-byte PCIe bursts to WC BAR1 with zero partial flushes. Unwritten slots are zeroed inline in both
    // shadow and WC BAR1 without a separate pre-pass memset.
    // An empty register-bound asm barrier on the loaded vectors prevents Clang's LoopIdiomRecognize from folding
    // the full-mask loop into a libc/CRT memcpy (which may issue backward or rep-movsb stores that break WC burst
    // ordering) without clobbering "memory" on every 32-byte slot.
    const __m256i zero = _mm256_setzero_si256();
    if (__builtin_expect(n_slots <= 64u, 1)) {
        const uint64_t mask = written.lo;
        const uint64_t full_mask = (n_slots == 64u) ? ~uint64_t{0} : ((uint64_t{1} << n_slots) - 1u);
        if (__builtin_expect(mask == full_mask, 1)) {
            size_t i = 0;
            for (; i + 4u <= n_slots; i += 4u) {
                const size_t off = i * 32u;
                __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(shadow + off));
                __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(shadow + off + 32u));
                __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(shadow + off + 64u));
                __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(shadow + off + 96u));
                __asm__ __volatile__("" : "+x"(v0), "+x"(v1), "+x"(v2), "+x"(v3));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(wc_dst + off), v0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(wc_dst + off + 32u), v1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(wc_dst + off + 64u), v2);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(wc_dst + off + 96u), v3);
            }
            for (; i < n_slots; ++i) {
                __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(shadow + i * 32u));
                __asm__ __volatile__("" : "+x"(v));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(wc_dst + i * 32u), v);
            }
            __asm__ __volatile__("" : : : "memory");
            return;
        }
        uint64_t m = mask;
        for (size_t i = 0; i < n_slots; ++i, m >>= 1) {
            __m256i v;
            if (__builtin_expect((m & 1u) != 0, 1)) {
                v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(shadow + i * 32u));
            } else {
                v = zero;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(shadow + i * 32u), zero);
            }
            __asm__ __volatile__("" : "+x"(v));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(wc_dst + i * 32u), v);
        }
        __asm__ __volatile__("" : : : "memory");
        return;
    }
    for (size_t i = 0; i < n_slots; ++i) {
        __m256i v;
        if (__builtin_expect(written.test(i), 1)) {
            v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(shadow + i * 32u));
        } else {
            v = zero;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(shadow + i * 32u), zero);
        }
        __asm__ __volatile__("" : "+x"(v));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(wc_dst + i * 32u), v);
    }
    __asm__ __volatile__("" : : : "memory");
}

__attribute__((target("avx2"))) void stream_stage_to_shadow_and_wc_avx2(uint8_t* __restrict__ wc_dst,
                                                                        uint8_t* __restrict__ shadow,
                                                                        const uint8_t* __restrict__ stage,
                                                                        size_t n_slots,
                                                                        const DescWrittenMask& written) noexcept {
    const __m256i zero = _mm256_setzero_si256();
    for (size_t i = 0; i < n_slots; ++i) {
        __m256i v = written.test(i) ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(stage + i * 32u)) : zero;
        __asm__ __volatile__("" : "+x"(v));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(shadow + i * 32u), v);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(wc_dst + i * 32u), v);
    }
    __asm__ __volatile__("" : : : "memory");
}
#endif

void stream_shadow_to_wc(uint8_t* wc_dst, uint8_t* shadow, size_t n_slots, const DescWrittenMask& written) noexcept {
#if defined(__AVX2__)
    stream_shadow_to_wc_avx2(wc_dst, shadow, n_slots, written);
    return;
#elif defined(__x86_64__)
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    if (__builtin_expect(has_avx2, 1)) {
        stream_shadow_to_wc_avx2(wc_dst, shadow, n_slots, written);
        return;
    }
#endif
    static constexpr uint8_t kZero32[32]{};
    for (size_t i = 0; i < n_slots; ++i) {
        if (written.test(i)) {
            std::memcpy(wc_dst + i * 32u, shadow + i * 32u, 32u);
        } else {
            std::memset(shadow + i * 32u, 0, 32u);
            std::memcpy(wc_dst + i * 32u, kZero32, 32u);
        }
    }
}

void stream_stage_to_shadow_and_wc(uint8_t* wc_dst, uint8_t* shadow, const uint8_t* stage, size_t n_slots,
                                   const DescWrittenMask& written) noexcept {
#if defined(__AVX2__)
    stream_stage_to_shadow_and_wc_avx2(wc_dst, shadow, stage, n_slots, written);
    return;
#elif defined(__x86_64__)
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    if (__builtin_expect(has_avx2, 1)) {
        stream_stage_to_shadow_and_wc_avx2(wc_dst, shadow, stage, n_slots, written);
        return;
    }
#endif
    static constexpr uint8_t kZero32[32]{};
    for (size_t i = 0; i < n_slots; ++i) {
        const uint8_t* src = written.test(i) ? (stage + i * 32u) : kZero32;
        std::memcpy(shadow + i * 32u, src, 32u);
        std::memcpy(wc_dst + i * 32u, src, 32u);
    }
}

__attribute__((noinline)) uint8_t* acquire_checking_desc_stage_cold(size_t bytes) noexcept {
    static thread_local std::vector<uint8_t> tls_stage;
    if (tls_stage.size() < bytes)
        tls_stage.resize(bytes);
    return tls_stage.data();
}

__attribute__((always_inline)) inline uint32_t desc_null_class(uint32_t e) noexcept {
    return (e & 0x8000u) ? 4u : ((e >> 12) & 3u);
}

__attribute__((always_inline)) inline void store_slot32_shadow_and_wc(uint8_t* shadow_dst, uint8_t* wc_dst,
                                                                      const uint8_t* src) noexcept {
#if defined(__AVX2__)
    __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
    __asm__ __volatile__("" : "+x"(v));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(shadow_dst), v);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(wc_dst), v);
#else
    uint8_t tmp[32];
    std::memcpy(tmp, src, 32u);
    std::memcpy(shadow_dst, tmp, 32u);
    std::memcpy(wc_dst, tmp, 32u);
#endif
}

__attribute__((always_inline)) inline void zero_slot32_shadow_and_wc(uint8_t* shadow_dst, uint8_t* wc_dst) noexcept {
#if defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256();
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(shadow_dst), zero);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(wc_dst), zero);
#else
    static constexpr uint8_t kZero32[32]{};
    std::memcpy(shadow_dst, kZero32, 32u);
    std::memcpy(wc_dst, kZero32, 32u);
#endif
}

[[gnu::noinline]] void write_slot_direct_cold(uint64_t wc_dst, uint32_t dst_slot, const uint8_t* read_src) noexcept {
    // Direct write path (non-shadow destination such as host-import or Range A/B, or a degenerate entry with
    // dst_slot >= n_slots). Mirror into WB shadow if that individual slot falls inside the shadow window.
    const uint64_t slot_va = wc_dst + size_t(dst_slot) * 32u;
    if (uint8_t* slot_shadow = host::gfx::memory::range_c_shadow_write_ptr(slot_va, 32u)) {
        host::gfx::memory::DescriptorCheckingWriteGuard lk(slot_va, 32u);
        std::memcpy(slot_shadow, read_src, 32u);
        std::memcpy(reinterpret_cast<uint8_t*>(slot_va), read_src, 32u);
    } else {
        std::memcpy(reinterpret_cast<uint8_t*>(slot_va), read_src, 32u);
    }
}

[[gnu::noinline]] void zero_unwritten_slots_small_cold(uint8_t* wc_ptr, uint8_t* shadow, uint64_t unwritten) noexcept {
    while (unwritten) {
        const uint32_t slot = static_cast<uint32_t>(__builtin_ctzll(unwritten));
        unwritten &= unwritten - 1u;
        const size_t off = size_t(slot) * 32u;
        zero_slot32_shadow_and_wc(shadow + off, wc_ptr + off);
    }
}

[[gnu::noinline]] void zero_unwritten_slots_large_cold(uint8_t* wc_ptr, uint8_t* shadow, size_t n_slots,
                                                       const DescWrittenMask& written) noexcept {
    const size_t capped = std::min<size_t>(n_slots, 1024u);
    const size_t n_words = (capped + 63u) >> 6;
    for (size_t w = 0; w < n_words; ++w) {
        const size_t base_slot = w << 6;
        const size_t rem = capped - base_slot;
        const uint64_t valid_mask = (rem >= 64u) ? ~uint64_t{0} : ((uint64_t{1} << rem) - 1u);
        const uint64_t wmask = (w == 0) ? written.lo : written.hi[w - 1u];
        uint64_t unwritten = valid_mask & ~wmask;
        while (unwritten) {
            const size_t b = static_cast<size_t>(__builtin_ctzll(unwritten));
            unwritten &= unwritten - 1u;
            const size_t off = (base_slot + b) * 32u;
            zero_slot32_shadow_and_wc(shadow + off, wc_ptr + off);
        }
    }
    for (size_t s = 1024u; s < n_slots; ++s) {
        const size_t off = s * 32u;
        zero_slot32_shadow_and_wc(shadow + off, wc_ptr + off);
    }
}

template <typename WriteSlotFn>
__attribute__((always_inline)) inline void
for_each_desc_entry(uint64_t cmd_ctx, const uint8_t* entries, uint32_t srv_count, uint32_t uav_count,
                    uint32_t cbv_count, DescInlineUploadThunkFn srv_thunk, DescInlineUploadThunkFn cbv_thunk,
                    WriteSlotFn&& write_slot) noexcept {
    auto* const srv_views = reinterpret_cast<uint64_t*>(cmd_ctx + kDescCtxSrvViewsOff);
    const auto* const uav_views = reinterpret_cast<const uint64_t*>(cmd_ctx + kDescCtxUavViewsOff);
    auto* const cbv_buffers = reinterpret_cast<uint64_t*>(cmd_ctx + kDescCtxCbvBuffersOff);
    auto* const srv_inline_bytes = reinterpret_cast<uint16_t*>(cmd_ctx + kDescCtxSrvInlineBytesOff);
    auto* const cbv_inline_bytes = reinterpret_cast<uint16_t*>(cmd_ctx + kDescCtxCbvInlineBytesOff);

    uint32_t ent_idx = 0;

    // 1. SRV entries (layout[0xb]): lazy inline upload via `srv_thunk` when `srv_inline_bytes[slot] != 0`.
    if (srv_count) {
        const uint8_t* const* const null_srv = g_desc_null_srv;
        for (uint32_t i = 0; i < srv_count; ++i, ++ent_idx) {
            uint32_t e = 0;
            std::memcpy(&e, entries + size_t(ent_idx) * 4u, sizeof e);
            const uint32_t slot = e & 0x7ffu;
            uint64_t view = 0;
            const uint16_t inline_sz = srv_inline_bytes[slot];
            if (__builtin_expect(inline_sz != 0, 0)) {
                srv_inline_bytes[slot] = 0;
                view = srv_thunk(cmd_ctx, slot, srv_views[slot], inline_sz);
                srv_views[slot] = view;
            } else {
                view = srv_views[slot];
            }
            const uint8_t* src = nullptr;
            if (__builtin_expect(view != 0, 1))
                std::memcpy(&src, reinterpret_cast<const void*>(view + 0x18ull), sizeof src);
            else
                src = null_srv[desc_null_class(e)];
            write_slot((e >> 16) & 0x3ffu, src);
        }
    }

    // 2. UAV entries (layout[0xd]): no lazy inline upload.
    if (uav_count) {
        const uint8_t* const* const null_uav = g_desc_null_uav;
        for (uint32_t i = 0; i < uav_count; ++i, ++ent_idx) {
            uint32_t e = 0;
            std::memcpy(&e, entries + size_t(ent_idx) * 4u, sizeof e);
            const uint32_t slot = e & 0x7ffu;
            const uint64_t view = uav_views[slot];
            const uint8_t* src = nullptr;
            if (__builtin_expect(view != 0, 1))
                std::memcpy(&src, reinterpret_cast<const void*>(view + 0x18ull), sizeof src);
            else
                src = null_uav[desc_null_class(e)];
            write_slot((e >> 16) & 0x3ffu, src);
        }
    }

    // 3. CBV entries (layout[0xf]): lazy inline upload via `cbv_thunk` when `cbv_inline_bytes[slot] != 0`; descriptor
    //    pointer lives at `buf + 0x38` (vs `+0x18` for SRV/UAV), and null fallback uses single `*g_desc_null_cbv`.
    if (cbv_count) {
        const uint8_t* const* const null_cbv = g_desc_null_cbv;
        for (uint32_t i = 0; i < cbv_count; ++i, ++ent_idx) {
            uint32_t e = 0;
            std::memcpy(&e, entries + size_t(ent_idx) * 4u, sizeof e);
            const uint32_t slot = e & 0x7ffu;
            uint64_t buf = 0;
            const uint16_t inline_sz = cbv_inline_bytes[slot];
            if (__builtin_expect(inline_sz != 0, 0)) {
                cbv_inline_bytes[slot] = 0;
                buf = cbv_thunk(cmd_ctx, slot, cbv_buffers[slot], inline_sz);
                cbv_buffers[slot] = buf;
            } else {
                buf = cbv_buffers[slot];
            }
            const uint8_t* src = nullptr;
            if (__builtin_expect(buf != 0, 1))
                std::memcpy(&src, reinterpret_cast<const void*>(buf + 0x38ull), sizeof src);
            else
                src = *null_cbv;
            write_slot((e >> 16) & 0x3ffu, src);
        }
    }
}

[[gnu::noinline]] void desc_table_build_shadow_large_1pass(uint64_t cmd_ctx, const uint8_t* entries, uint16_t n_slots,
                                                           uint32_t srv_count, uint32_t uav_count, uint32_t cbv_count,
                                                           uint64_t wc_dst, uint8_t* shadow,
                                                           const host::gfx::memory::RangeCShadowView* rcs_view,
                                                           DescInlineUploadThunkFn srv_thunk,
                                                           DescInlineUploadThunkFn cbv_thunk) noexcept {
    const uint64_t rcs_lo = rcs_view->lo;
    const uint64_t rcs_max_off = rcs_view->size - 32u;
    const uint64_t rcs_delta = static_cast<uint64_t>(rcs_view->delta);
    auto* const wc_ptr = reinterpret_cast<uint8_t*>(wc_dst);
    DescWrittenMask written;
    written.init(n_slots);
    for_each_desc_entry(cmd_ctx, entries, srv_count, uav_count, cbv_count, srv_thunk, cbv_thunk,
                        [&](uint32_t dst_slot, const uint8_t* src) noexcept {
                            const uint64_t gva = reinterpret_cast<uint64_t>(src);
                            const uint8_t* const read_src = reinterpret_cast<const uint8_t*>(
                                ((gva - rcs_lo) <= rcs_max_off) ? (gva + rcs_delta) : gva);
                            if (__builtin_expect(dst_slot < n_slots, 1)) {
                                const size_t dst_off = size_t(dst_slot) * 32u;
                                store_slot32_shadow_and_wc(shadow + dst_off, wc_ptr + dst_off, read_src);
                                written.mark(dst_slot);
                                return;
                            }
                            write_slot_direct_cold(wc_dst, dst_slot, read_src);
                        });
    zero_unwritten_slots_large_cold(wc_ptr, shadow, n_slots, written);
    __asm__ __volatile__("" : : : "memory");
}

[[gnu::noinline]] void desc_table_build_cold(uint64_t cmd_ctx, const uint8_t* entries, uint16_t n_slots,
                                             uint32_t srv_count, uint32_t uav_count, uint32_t cbv_count,
                                             uint64_t wc_dst, uint8_t* shadow,
                                             const host::gfx::memory::RangeCShadowView* rcs_view, bool rcs_spot,
                                             bool checking, DescInlineUploadThunkFn srv_thunk,
                                             DescInlineUploadThunkFn cbv_thunk) noexcept {
    const size_t bytes = size_t(n_slots) * 32u;
    uint8_t* build_dst = nullptr;
    if (shadow)
        build_dst = checking ? acquire_checking_desc_stage_cold(bytes) : shadow;

    DescWrittenMask written;
    if (shadow)
        written.init(n_slots);

    for_each_desc_entry(cmd_ctx, entries, srv_count, uav_count, cbv_count, srv_thunk, cbv_thunk,
                        [&](uint32_t dst_slot, const uint8_t* src) noexcept {
                            const uint8_t* read_src = src;
                            if (rcs_spot) {
                                read_src =
                                    static_cast<const uint8_t*>(host::gfx::memory::descriptor_read_ptr(src, 32u));
                            } else if (rcs_view) {
                                const uint64_t gva = reinterpret_cast<uint64_t>(src);
                                const uint64_t off = gva - rcs_view->lo;
                                if (off < rcs_view->size && 32u <= rcs_view->size - off)
                                    read_src =
                                        reinterpret_cast<const uint8_t*>(gva + static_cast<uint64_t>(rcs_view->delta));
                            }
                            if (shadow != nullptr && dst_slot < n_slots) {
                                std::memcpy(build_dst + size_t(dst_slot) * 32u, read_src, 32u);
                                written.mark(dst_slot);
                                return;
                            }
                            write_slot_direct_cold(wc_dst, dst_slot, read_src);
                        });

    if (!shadow)
        return;

    auto* const wc_ptr = reinterpret_cast<uint8_t*>(wc_dst);
    if (checking) {
        host::gfx::memory::DescriptorCheckingWriteGuard chk_lk(wc_dst, bytes);
        stream_stage_to_shadow_and_wc(wc_ptr, shadow, build_dst, n_slots, written);
        return;
    }
    stream_shadow_to_wc(wc_ptr, shadow, n_slots, written);
}

// Single-pass C++ replacement for `gfxCommandContext_BuildDescriptorTable` (0x144d9efd0) and
// `gfxComputeContext_BuildDescriptorTable` (0x144eec8e0). In the common steady-state Range C path (`shadow != nullptr
// && !checking && !rcs_spot`), loads each 32-byte source descriptor once (branchlessly redirecting Range A/B sources
// to WB shadow) and writes directly to both WB shadow and WC BAR1 in a single pass, zeroing only unwritten slots at
// the end (eliminating the second-pass shadow re-read and L1 store-forwarding stalls). Under `--checking`, builds into
// a private stage first so lazy inline-upload thunks run outside `DescriptorCheckingWriteGuard` (deadlock-free), then
// commits shadow + WC BAR1 atomically under the guard. When `wc_dst` lies outside the WB shadow (e.g. host-import or
// Range A/B), writes directly to `wc_dst` matching stock behavior bit-for-bit.
template <uint64_t kCtxSubOff>
inline void desc_table_build_impl(uint64_t ctx_off, const uint8_t* layout, uint64_t wc_dst,
                                  DescInlineUploadThunkFn srv_thunk, DescInlineUploadThunkFn cbv_thunk) noexcept {
    if (__builtin_expect(!layout || !ctx_off || !wc_dst, 0))
        return;
    uint16_t n_slots = 0;
    std::memcpy(&n_slots, layout + 8, sizeof n_slots);
    const uint32_t srv_count = layout[0xb];
    const uint32_t uav_count = layout[0xd];
    const uint32_t cbv_count = layout[0xf];
    if (__builtin_expect(n_slots == 0 && (srv_count | uav_count | cbv_count) == 0, 0))
        return;

    const uint64_t cmd_ctx = ctx_off - kCtxSubOff;
    const uint8_t* const entries = layout + 0x18;

    const size_t bytes = size_t(n_slots) * 32u;
    const host::gfx::memory::RangeCShadow& rcs = host::gfx::memory::range_c_shadow_state();
    const uintptr_t rcs_raw = rcs.view_tagged.load(std::memory_order_acquire);
    const auto* const rcs_view = reinterpret_cast<const host::gfx::memory::RangeCShadowView*>(rcs_raw & ~uintptr_t(1u));
    const bool rcs_spot =
        ((rcs_raw & uintptr_t(1u)) != 0u) ||
        (rcs_view && __builtin_expect(rcs.spot_check_fn.load(std::memory_order_relaxed) != nullptr, 0));
    uint8_t* shadow = nullptr;
    if (bytes && rcs_view) {
        const uint64_t off = wc_dst - rcs_view->lo;
        if (off < rcs_view->size && bytes <= rcs_view->size - off)
            shadow = reinterpret_cast<uint8_t*>(wc_dst + static_cast<uint64_t>(rcs_view->delta));
    }
    const bool checking =
        shadow != nullptr && __builtin_expect(rcs.descriptor_checking_active.load(std::memory_order_relaxed), 0);

    if (__builtin_expect(shadow != nullptr && !checking && !rcs_spot, 1)) {
        if (__builtin_expect(n_slots <= 64u, 1)) {
            const uint64_t rcs_lo = rcs_view->lo;
            const uint64_t rcs_max_off = rcs_view->size - 32u;
            const uint64_t rcs_delta = static_cast<uint64_t>(rcs_view->delta);
            auto* const wc_ptr = reinterpret_cast<uint8_t*>(wc_dst);
            uint64_t written_lo = 0;
            for_each_desc_entry(cmd_ctx, entries, srv_count, uav_count, cbv_count, srv_thunk, cbv_thunk,
                                [&](uint32_t dst_slot, const uint8_t* src) noexcept {
                                    const uint64_t gva = reinterpret_cast<uint64_t>(src);
                                    const uint8_t* const read_src = reinterpret_cast<const uint8_t*>(
                                        ((gva - rcs_lo) <= rcs_max_off) ? (gva + rcs_delta) : gva);
                                    if (__builtin_expect(dst_slot < n_slots, 1)) {
                                        const size_t dst_off = size_t(dst_slot) * 32u;
                                        store_slot32_shadow_and_wc(shadow + dst_off, wc_ptr + dst_off, read_src);
                                        written_lo |= (uint64_t{1} << dst_slot);
                                        return;
                                    }
                                    write_slot_direct_cold(wc_dst, dst_slot, read_src);
                                });
            const uint64_t full_mask = (n_slots == 64u) ? ~uint64_t{0} : ((uint64_t{1} << n_slots) - 1u);
            const uint64_t unwritten = full_mask & ~written_lo;
            if (__builtin_expect(unwritten != 0u, 0))
                zero_unwritten_slots_small_cold(wc_ptr, shadow, unwritten);
            __asm__ __volatile__("" : : : "memory");
            return;
        }
        desc_table_build_shadow_large_1pass(cmd_ctx, entries, n_slots, srv_count, uav_count, cbv_count, wc_dst, shadow,
                                            rcs_view, srv_thunk, cbv_thunk);
        return;
    }

    desc_table_build_cold(cmd_ctx, entries, n_slots, srv_count, uav_count, cbv_count, wc_dst, shadow, rcs_view,
                          rcs_spot, checking, srv_thunk, cbv_thunk);
}

// Range A persistent descriptor intrusive free list (`0x1475e74e0..0x1475e74f7`):
// In Direct Live ReBAR mode (Windows WDDM), Range A sits in WC BAR1 with an A+B+C WB `RangeCShadow`. Keeping the
// 4-byte intrusive `next_index` links in WB `RangeCShadow` (falling back to live `slot_va` if shadow is inactive)
// eliminates WC BAR1 reads/writes on descriptor allocation and retirement while preserving the exact lock-free
// ABA-tagged Treiber stack layout in `.data` (`0x1475e74e0`).
struct RangeAPersistentFreeList {
    void* heap;
    uint64_t base;
    std::atomic<uint64_t> head;
};
static_assert(sizeof(RangeAPersistentFreeList) == 24);
static_assert(offsetof(RangeAPersistentFreeList, heap) == 0);
static_assert(offsetof(RangeAPersistentFreeList, base) == 8);
static_assert(offsetof(RangeAPersistentFreeList, head) == 16);
static_assert(std::atomic<uint64_t>::is_always_lock_free);

void* const* g_pass_desc_gfx_device = nullptr;
const uint32_t* g_pass_desc_stride = nullptr;
const uint64_t* g_pass_desc_arena_cpu_base = nullptr;
const uint64_t* g_pass_desc_arena_size = nullptr;
const uint64_t* g_pass_desc_arena_gpu_base = nullptr;

struct PassDescResourceDesc {
    uint32_t dimension;
    uint32_t pad0;
    uint64_t alignment;
    uint64_t width;
    uint32_t height;
    uint16_t depth_or_array_size;
    uint16_t mip_levels;
    uint32_t format;
    uint32_t sample_count;
    uint32_t sample_quality;
    uint32_t layout;
    uint32_t flags;
    uint32_t pad1;
};
static_assert(sizeof(PassDescResourceDesc) == 0x38);
static_assert(offsetof(PassDescResourceDesc, width) == 0x10);
static_assert(offsetof(PassDescResourceDesc, layout) == 0x2c);
static_assert(offsetof(PassDescResourceDesc, flags) == 0x30);

struct PassDescAddressSrvDesc {
    uint32_t format;
    uint32_t view_dimension;
    uint32_t shader4_component_mapping;
    uint32_t pad_0c;
    uint64_t first_element;
    uint32_t num_elements;
    uint32_t structure_byte_stride;
    uint32_t flags;
    uint32_t pad_24;
    uint64_t gpu_va;
    uint32_t image_format;
    uint32_t reserved_34;
    uint64_t reserved_38;
};
static_assert(sizeof(PassDescAddressSrvDesc) == 0x40);
static_assert(offsetof(PassDescAddressSrvDesc, first_element) == 0x10);
static_assert(offsetof(PassDescAddressSrvDesc, num_elements) == 0x18);
static_assert(offsetof(PassDescAddressSrvDesc, structure_byte_stride) == 0x1c);
static_assert(offsetof(PassDescAddressSrvDesc, flags) == 0x20);
static_assert(offsetof(PassDescAddressSrvDesc, gpu_va) == 0x28);
static_assert(offsetof(PassDescAddressSrvDesc, image_format) == 0x30);

using PassDescSlot70Fn = __attribute__((ms_abi)) void (*)(void* dev, const PassDescResourceDesc* res_desc,
                                                          const PassDescAddressSrvDesc* srv_desc, uint64_t dest_va);

using RangeASuballocAllocFn = __attribute__((ms_abi)) void (*)(void* suballoc, uint64_t* out_base, uint64_t count,
                                                               uint32_t align);
void* g_range_a_main_desc_heap = nullptr;
RangeASuballocAllocFn g_range_a_suballoc_alloc = nullptr;
RangeAPersistentFreeList* g_range_a_free_list = nullptr;

bool bind_range_a_free_list_targets(const PatchSite& p, const char* patch_name, std::string& err) {
    uint64_t fl = 0, fl_base = 0, fl_head = 0;
    if (!p.target("free_list", fl, err) || !p.target("free_list_base", fl_base, err) ||
        !p.target("free_list_head", fl_head, err))
        return false;
    if (fl_base != fl + 8u || fl_head != fl + 16u) {
        err = std::string(patch_name) + ": unexpected gfx_persistent_descriptor_free_list layout";
        return false;
    }
    auto* const ptr = reinterpret_cast<RangeAPersistentFreeList*>(fl);
    if (g_range_a_free_list && g_range_a_free_list != ptr) {
        err = std::string(patch_name) + ": free_list address disagrees with sibling Range A freelist patch";
        return false;
    }
    g_range_a_free_list = ptr;
    return true;
}

} // namespace

extern "C" {

__attribute__((ms_abi)) void host_ge_desc_table_build_gfx(uint64_t ctx_off, const uint8_t* layout,
                                                          uint64_t wc_dst) noexcept {
    desc_table_build_impl<kDescCtxSubOffGfx>(ctx_off, layout, wc_dst, g_desc_gfx_srv_thunk, g_desc_gfx_cbv_thunk);
}

__attribute__((ms_abi)) void host_ge_desc_table_build_cmp(uint64_t ctx_off, const uint8_t* layout,
                                                          uint64_t wc_dst) noexcept {
    desc_table_build_impl<kDescCtxSubOffCmp>(ctx_off, layout, wc_dst, g_desc_cmp_srv_thunk, g_desc_cmp_cbv_thunk);
}

// Replaces gfxPassDescriptorTable_UpdateRawSrv (0x144e31b30): writes the 0x7fc-byte structured buffer SRV directly
// into the Range B pass descriptor table slot via ID3D12Device11 slot 70 instead of racing on the 6 shared Range A
// staging slots at gfx_staging_raw_srv_descriptors (0x1475e75a0) and copying through slot 24.
__attribute__((ms_abi)) void host_ge_pass_desc_update_raw_srv(const uint8_t* table, uint32_t binding_handle,
                                                              uint64_t buffer_cpu) noexcept {
    if (__builtin_expect(!table || !g_pass_desc_gfx_device || !g_pass_desc_stride, 0))
        return;
    void* const dev = *g_pass_desc_gfx_device;
    if (__builtin_expect(!dev, 0))
        return;

    uint64_t layout_raw = 0;
    std::memcpy(&layout_raw, table + 0x08u, sizeof(layout_raw));
    const auto* const layout = reinterpret_cast<const uint8_t*>(layout_raw & ~3ull);
    if (__builtin_expect(!layout, 0))
        return;

    const uint32_t count = static_cast<uint32_t>(layout[0x0au]) + static_cast<uint32_t>(layout[0x0bu]);
    if (count == 0)
        return;

    const uint32_t target = (binding_handle & 0xffffu) >> 2u;
    const auto* const entries = reinterpret_cast<const uint32_t*>(layout + 0x18u);
    uint32_t matched = 0;
    bool found = false;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t e = entries[i];
        if ((e & 0x8000u) != 0 && (e & 0x7ffu) == target) {
            matched = e;
            found = true;
            break;
        }
    }
    if (!found)
        return;

    uint64_t table_cpu_base = 0;
    std::memcpy(&table_cpu_base, table + 0x10u, sizeof(table_cpu_base));
    const uint32_t slot_idx = (matched >> 16u) & 0x3ffu;
    const uint64_t dest_va =
        table_cpu_base + static_cast<uint64_t>(slot_idx) * static_cast<uint64_t>(*g_pass_desc_stride);

    uint64_t buffer_gpu = buffer_cpu;
    if (g_pass_desc_arena_cpu_base && g_pass_desc_arena_size && g_pass_desc_arena_gpu_base) {
        const uint64_t cbase = *g_pass_desc_arena_cpu_base;
        const uint64_t asize = *g_pass_desc_arena_size;
        if (cbase <= buffer_cpu && buffer_cpu - cbase < asize)
            buffer_gpu = (buffer_cpu - cbase) + *g_pass_desc_arena_gpu_base;
    }

    PassDescResourceDesc res_desc{};
    res_desc.dimension = 1u; // D3D12_RESOURCE_DIMENSION_BUFFER
    res_desc.width = 0x7fcull;
    res_desc.height = 1u;
    res_desc.depth_or_array_size = 1u;
    res_desc.mip_levels = 1u;
    res_desc.format = 0u; // DXGI_FORMAT_UNKNOWN
    res_desc.sample_count = 1u;
    res_desc.sample_quality = 0u;
    res_desc.layout = 1u; // D3D12_TEXTURE_LAYOUT_ROW_MAJOR
    res_desc.flags = 0u;

    PassDescAddressSrvDesc srv_desc{};
    srv_desc.format = 0u;
    srv_desc.view_dimension = 1u; // D3D12_SRV_DIMENSION_BUFFER
    srv_desc.shader4_component_mapping = 0x1688u;
    srv_desc.first_element = 0u;
    srv_desc.num_elements = 1u;
    srv_desc.structure_byte_stride = 0x7fcu;
    srv_desc.flags = 0u;
    srv_desc.gpu_va = buffer_gpu;
    srv_desc.image_format = 0u; // grcFormat_GetXboxImageFormat(DXGI_FORMAT_UNKNOWN) == 0

    auto* const vtbl = *reinterpret_cast<void* const* const*>(dev);
    auto fn70 = reinterpret_cast<PassDescSlot70Fn>(vtbl[70]);
    fn70(dev, &res_desc, &srv_desc, dest_va);
}

__attribute__((ms_abi)) void host_ge_range_a_freelist_init(uint64_t count) noexcept {
    if (__builtin_expect(!g_range_a_suballoc_alloc || !g_range_a_main_desc_heap || !g_range_a_free_list, 0))
        return;
    uint64_t base = 0;
    g_range_a_suballoc_alloc(g_range_a_main_desc_heap, &base, count, 1u);
    if (!base)
        return;
    void* const heap = *reinterpret_cast<void* const*>(g_range_a_main_desc_heap);
    g_range_a_free_list->heap = heap;
    g_range_a_free_list->base = base;
    if (__builtin_expect(count == 0, 0)) {
        g_range_a_free_list->head.store(0xffffffffull, std::memory_order_release);
        return;
    }
    const uint64_t stride = *reinterpret_cast<const uint64_t*>(static_cast<const uint8_t*>(heap) + 0x30u);
    if (__builtin_expect(!stride || count > UINT64_MAX / stride, 0))
        return;
    const bool mirror_live_for_checking = __builtin_expect(
        host::gfx::memory::range_c_shadow_state().descriptor_checking_active.load(std::memory_order_relaxed), 0);
    const uint64_t total_bytes = count * stride;
    if (uint8_t* const bulk_shadow = host::gfx::memory::range_c_shadow_write_ptr(base, total_bytes)) {
        for (uint64_t i = 0; i + 1 < count; ++i) {
            const uint32_t next_idx = static_cast<uint32_t>(i + 1);
            std::memcpy(bulk_shadow + i * stride, &next_idx, sizeof(next_idx));
            if (__builtin_expect(mirror_live_for_checking, 0))
                std::memcpy(reinterpret_cast<uint8_t*>(base + i * stride), &next_idx, sizeof(next_idx));
        }
        const uint32_t sentinel = 0xffffffffu;
        std::memcpy(bulk_shadow + (count - 1) * stride, &sentinel, sizeof(sentinel));
        if (__builtin_expect(mirror_live_for_checking, 0)) {
            std::memcpy(reinterpret_cast<uint8_t*>(base + (count - 1) * stride), &sentinel, sizeof(sentinel));
#if defined(__x86_64__)
            _mm_sfence();
#endif
        }
        g_range_a_free_list->head.store(0ull, std::memory_order_release);
        return;
    }
    for (uint64_t i = 0; i + 1 < count; ++i) {
        const uint32_t next_idx = static_cast<uint32_t>(i + 1);
        const uint64_t slot_va = base + i * stride;
        uint8_t* const sp = host::gfx::memory::range_c_shadow_write_ptr(slot_va, sizeof(uint32_t));
        std::memcpy(sp ? sp : reinterpret_cast<uint8_t*>(slot_va), &next_idx, sizeof(next_idx));
        if (__builtin_expect(sp && mirror_live_for_checking, 0))
            std::memcpy(reinterpret_cast<uint8_t*>(slot_va), &next_idx, sizeof(next_idx));
    }
    const uint32_t sentinel = 0xffffffffu;
    const uint64_t last_va = base + (count - 1) * stride;
    uint8_t* const last_sp = host::gfx::memory::range_c_shadow_write_ptr(last_va, sizeof(uint32_t));
    std::memcpy(last_sp ? last_sp : reinterpret_cast<uint8_t*>(last_va), &sentinel, sizeof(sentinel));
    if (__builtin_expect(last_sp && mirror_live_for_checking, 0)) {
        std::memcpy(reinterpret_cast<uint8_t*>(last_va), &sentinel, sizeof(sentinel));
#if defined(__x86_64__)
        _mm_sfence();
#endif
    }
    g_range_a_free_list->head.store(0ull, std::memory_order_release);
}

__attribute__((ms_abi)) void host_ge_range_a_freelist_alloc(uint64_t* out_slot) noexcept {
    if (__builtin_expect(!out_slot, 0))
        return;
    RangeAPersistentFreeList* const fl = g_range_a_free_list;
    if (__builtin_expect(!fl || !fl->heap, 0)) {
        *out_slot = 0;
        return;
    }
    const uint64_t base = fl->base;
    const uint64_t stride = *reinterpret_cast<const uint64_t*>(static_cast<const uint8_t*>(fl->heap) + 0x30u);
    uint64_t cur = fl->head.load(std::memory_order_acquire);
    for (;;) {
        const uint32_t idx = static_cast<uint32_t>(cur);
        if (__builtin_expect(idx == 0xffffffffu, 0)) {
            *out_slot = 0;
            return;
        }
        const uint64_t slot_va = base + uint64_t(idx) * stride;
        // Use range_c_shadow_write_ptr (not descriptor_read_ptr) so --checking descriptor spot-checks never compare
        // shadow-only free-list next_index links against live BAR1.
        const uint8_t* const sp = host::gfx::memory::range_c_shadow_write_ptr(slot_va, sizeof(uint32_t));
        const auto* const link_ptr =
            reinterpret_cast<const uint32_t*>(sp ? sp : reinterpret_cast<const uint8_t*>(slot_va));
        const uint32_t next_idx = __atomic_load_n(link_ptr, __ATOMIC_RELAXED);
        const uint64_t next_head = (cur & 0xffffffff00000000ull) | uint64_t(next_idx);
        if (fl->head.compare_exchange_weak(cur, next_head, std::memory_order_acq_rel, std::memory_order_acquire)) {
            *out_slot = slot_va;
            return;
        }
    }
}

__attribute__((ms_abi)) void host_ge_range_a_freelist_free(uint64_t slot_va) noexcept {
    // Notify the bindless descriptor checker BEFORE pushing the slot onto gfx_persistent_descriptor_free_list so
    // concurrent AllocPersistent pops never race ahead of marking the slot freed/uninitialized (single hook at
    // 0x144fb0580 serving both Direct Live ReBAR WB shadow and --checking observation).
    if (auto fn = g_state.sink_note_persistent_desc_free.load(std::memory_order_acquire))
        fn(g_state.sink_ctx.load(std::memory_order_relaxed), slot_va);
    RangeAPersistentFreeList* const fl = g_range_a_free_list;
    if (__builtin_expect(!fl || !fl->heap, 0))
        return;
    const uint64_t base = fl->base;
    const uint64_t stride = *reinterpret_cast<const uint64_t*>(static_cast<const uint8_t*>(fl->heap) + 0x30u);
    if (__builtin_expect(!stride || !slot_va || slot_va < base, 0))
        return;
    const uint32_t idx = static_cast<uint32_t>((slot_va - base) / stride);
    uint8_t* const sp = host::gfx::memory::range_c_shadow_write_ptr(slot_va, sizeof(uint32_t));
    auto* const link_ptr = reinterpret_cast<uint32_t*>(sp ? sp : reinterpret_cast<uint8_t*>(slot_va));
    const bool mirror_live_for_checking =
        sp != nullptr &&
        __builtin_expect(
            host::gfx::memory::range_c_shadow_state().descriptor_checking_active.load(std::memory_order_relaxed), 0);
    uint64_t cur = fl->head.load(std::memory_order_acquire);
    for (;;) {
        const uint32_t prev_head = static_cast<uint32_t>(cur);
        if (__builtin_expect(mirror_live_for_checking, 0)) {
            host::gfx::memory::RangeCShadowWriteGuard lk(slot_va, sizeof(uint32_t));
            __atomic_store_n(link_ptr, prev_head, __ATOMIC_RELAXED);
            std::memcpy(reinterpret_cast<uint8_t*>(slot_va), &prev_head, sizeof(prev_head));
        } else {
            __atomic_store_n(link_ptr, prev_head, __ATOMIC_RELAXED);
        }
        const uint64_t next_head = ((cur & 0xffffffff00000000ull) | uint64_t(idx)) + 0x100000000ull;
        if (fl->head.compare_exchange_weak(cur, next_head, std::memory_order_acq_rel, std::memory_order_acquire))
            return;
    }
}

} // extern "C"

void* game_events_desc_table_build_gfx_entry() {
    return reinterpret_cast<void*>(&host_ge_desc_table_build_gfx);
}
void* game_events_desc_table_build_cmp_entry() {
    return reinterpret_cast<void*>(&host_ge_desc_table_build_cmp);
}
void* game_events_pass_desc_update_raw_srv_entry() {
    return reinterpret_cast<void*>(&host_ge_pass_desc_update_raw_srv);
}
void* game_events_range_a_freelist_init_entry() {
    return reinterpret_cast<void*>(&host_ge_range_a_freelist_init);
}
void* game_events_range_a_freelist_alloc_entry() {
    return reinterpret_cast<void*>(&host_ge_range_a_freelist_alloc);
}
void* game_events_range_a_freelist_free_entry() {
    return reinterpret_cast<void*>(&host_ge_range_a_freelist_free);
}

bool game_events_on_desc_table_build_gfx_applied(const PatchSite& p, std::string& err) {
    uint64_t null_srv = 0, null_uav = 0, null_cbv = 0, srv_thunk = 0, cbv_thunk = 0;
    if (!p.target("null_srv", null_srv, err) || !p.target("null_uav", null_uav, err) ||
        !p.target("null_cbv", null_cbv, err) || !p.target("srv_inline_thunk", srv_thunk, err) ||
        !p.target("cbv_inline_thunk", cbv_thunk, err))
        return false;
    g_desc_null_srv = reinterpret_cast<const uint8_t* const*>(null_srv);
    g_desc_null_uav = reinterpret_cast<const uint8_t* const*>(null_uav);
    g_desc_null_cbv = reinterpret_cast<const uint8_t* const*>(null_cbv);
    g_desc_gfx_srv_thunk = reinterpret_cast<DescInlineUploadThunkFn>(srv_thunk);
    g_desc_gfx_cbv_thunk = reinterpret_cast<DescInlineUploadThunkFn>(cbv_thunk);
    return true;
}

bool game_events_on_desc_table_build_cmp_applied(const PatchSite& p, std::string& err) {
    uint64_t null_srv = 0, null_uav = 0, null_cbv = 0, srv_thunk = 0, cbv_thunk = 0;
    if (!p.target("null_srv", null_srv, err) || !p.target("null_uav", null_uav, err) ||
        !p.target("null_cbv", null_cbv, err) || !p.target("srv_inline_thunk", srv_thunk, err) ||
        !p.target("cbv_inline_thunk", cbv_thunk, err))
        return false;
    g_desc_null_srv = reinterpret_cast<const uint8_t* const*>(null_srv);
    g_desc_null_uav = reinterpret_cast<const uint8_t* const*>(null_uav);
    g_desc_null_cbv = reinterpret_cast<const uint8_t* const*>(null_cbv);
    g_desc_cmp_srv_thunk = reinterpret_cast<DescInlineUploadThunkFn>(srv_thunk);
    g_desc_cmp_cbv_thunk = reinterpret_cast<DescInlineUploadThunkFn>(cbv_thunk);
    return true;
}

bool game_events_on_pass_desc_update_raw_srv_applied(const PatchSite& p, std::string& err) {
    uint64_t gfx_device = 0, desc_stride = 0, arena_cpu = 0, arena_size = 0, arena_gpu = 0;
    if (!p.target("gfx_device", gfx_device, err) || !p.target("desc_stride", desc_stride, err) ||
        !p.target("arena_cpu_base", arena_cpu, err) || !p.target("arena_size", arena_size, err) ||
        !p.target("arena_gpu_base", arena_gpu, err))
        return false;
    g_pass_desc_gfx_device = reinterpret_cast<void* const*>(gfx_device);
    g_pass_desc_stride = reinterpret_cast<const uint32_t*>(desc_stride);
    g_pass_desc_arena_cpu_base = reinterpret_cast<const uint64_t*>(arena_cpu);
    g_pass_desc_arena_size = reinterpret_cast<const uint64_t*>(arena_size);
    g_pass_desc_arena_gpu_base = reinterpret_cast<const uint64_t*>(arena_gpu);
    return true;
}

bool game_events_on_range_a_freelist_init_applied(const PatchSite& p, std::string& err) {
    uint64_t main_heap = 0, suballoc_alloc = 0;
    if (!p.target("main_desc_heap", main_heap, err) || !p.target("suballoc_alloc", suballoc_alloc, err))
        return false;
    if (!bind_range_a_free_list_targets(p, "memory.range_a_freelist_init", err))
        return false;
    g_range_a_main_desc_heap = reinterpret_cast<void*>(main_heap);
    g_range_a_suballoc_alloc = reinterpret_cast<RangeASuballocAllocFn>(suballoc_alloc);
    return true;
}

bool game_events_on_range_a_freelist_alloc_applied(const PatchSite& p, std::string& err) {
    return bind_range_a_free_list_targets(p, "memory.range_a_freelist_alloc", err);
}

bool game_events_on_range_a_freelist_free_applied(const PatchSite& p, std::string& err) {
    return bind_range_a_free_list_targets(p, "memory.range_a_freelist_free", err);
}

void game_events_bind_desc_table_build_for_test(const DescTableBuildTestBindings& b) noexcept {
    g_desc_null_srv = reinterpret_cast<const uint8_t* const*>(b.null_srv);
    g_desc_null_uav = reinterpret_cast<const uint8_t* const*>(b.null_uav);
    g_desc_null_cbv = reinterpret_cast<const uint8_t* const*>(b.null_cbv);
    g_desc_gfx_srv_thunk = reinterpret_cast<DescInlineUploadThunkFn>(b.gfx_srv_inline_thunk);
    g_desc_gfx_cbv_thunk = reinterpret_cast<DescInlineUploadThunkFn>(b.gfx_cbv_inline_thunk);
    g_desc_cmp_srv_thunk = reinterpret_cast<DescInlineUploadThunkFn>(b.cmp_srv_inline_thunk);
    g_desc_cmp_cbv_thunk = reinterpret_cast<DescInlineUploadThunkFn>(b.cmp_cbv_inline_thunk);
}

void game_events_bind_pass_desc_update_raw_srv_for_test(const PassDescUpdateRawSrvTestBindings& b) noexcept {
    g_pass_desc_gfx_device = b.gfx_device;
    g_pass_desc_stride = b.desc_stride;
    g_pass_desc_arena_cpu_base = b.arena_cpu_base;
    g_pass_desc_arena_size = b.arena_size;
    g_pass_desc_arena_gpu_base = b.arena_gpu_base;
}

void game_events_bind_range_a_freelist_for_test(const RangeAFreelistTestBindings& b) noexcept {
    g_range_a_main_desc_heap = b.main_desc_heap;
    g_range_a_suballoc_alloc = reinterpret_cast<RangeASuballocAllocFn>(b.suballoc_alloc);
    g_range_a_free_list = static_cast<RangeAPersistentFreeList*>(b.free_list);
}

} // namespace host::app
