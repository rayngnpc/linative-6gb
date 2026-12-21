#pragma once

// The native PC binding ABI (`abi native-v1`): what the host writes into the game's 32-byte shader-visible descriptor
// slots and which Vulkan descriptor-heap bindings a `native-v1` shader reads them through. Shared by the host writers
// (desc/hw_descriptors.h, d3d12_xs_descriptors.cpp, vk_buffers.cpp), the heap mappings (vk_pipelines.cpp), the shader
// helper header (tools/shader_overrides/native_binding.hlsli) and the static gate (tools/lift_abi_check.py reads the
// `k... = N;` constants below by name). Pure constexpr, no Vulkan.
//
// A slot carries Vulkan heap indices plus a kind tag next to the console words, which stay in place until stock
// translation and every lifted family stop reading them (Wave 4):
//
//   kind              w0            w1..w3          w4               w5                   w6            w7
//   raw/structured    V# w0         V# w1..w3       SSBO index (3/0) byte bias in the SSBO byte size
//   kNativeTag|kind|flags|stride typed buffer      V# w0         V# w1..w3       0                texel index (3/2|3/3)
//   byte size    kNativeTag|kind|flags|stride CBV               V# w0         V# w1..w3       UBO index (3/1)  dword
//   bias in the UBO byte size     kNativeTag|kCbv|flags AS SRV            slot BDA lo   slot BDA hi,0,0 TLAS element 0
//   0             kNativeTag|kAs texture SRV       sampled index T# w1..w4       (T# w4)          T# w5 + class[31:30]
//   image meta    0 texture UAV       sampled index T# w1..w4       (T# w4)          T# w5 + class[31:30] R64 index
//   storage index
//
// Biases: a Vulkan buffer descriptor starts at a multiple of minStorageBufferOffsetAlignment (16 on RTX 5080) or
// minUniformBufferOffsetAlignment, while a D3D12 raw view is 4-byte aligned and a structured one stride-aligned, so the
// descriptor starts at the view's address rounded down and the slot says how far in the view starts (the direct-slot
// path's `(w0 >> 2) & 3` bias, carried in the slot). An arena-window CBV's bias is its place in the window.
//
// Disambiguation: a texture's w7 is 0 (SRV) or a storage index below 2^23 (UAV), so bit 31 of w7 is set only on
// native buffer, CBV and AS slots. A slot whose words 4..7 are all zero is a legacy console buffer slot (or null).
// Index 0 of every partition is that partition's typed null descriptor: a slot whose view the host could not make
// reads zeros and drops stores, as robustBufferAccess2 does for any out-of-range access.
//
// Image metadata (pre-flight 1.3): T# word 5 bits 31:30 carry the view's numeric format class on SRVs and UAVs (stock
// translation reads only bits 0, 23 and 24 of word 5; the console's MAX_MIP/PERF_MOD stay put); SRV word 6 carries the
// logical extent (the T#'s WIDTH/HEIGHT: what the game created, not what is resident) with the class again, so a
// shader needing the logical size reads one word. Class = the typed image array a heap index must be read through:
// it equals the console FORMAT's numeric class (depth planes are float, stencil planes uint), never Vulkan's.

#include <cstdint>

namespace host::gfx::native_abi {

// ---------------------------------------------------------------- slot words
inline constexpr uint32_t kSlotWords = 8;
inline constexpr uint32_t kWordHeapIndex = 4; // buffer: SSBO index; CBV: UBO index; AS: TLAS slot element
inline constexpr uint32_t kWordAux = 5;       // buffer: texel index (0 when untyped); CBV: dword bias in its window
inline constexpr uint32_t kWordBytes = 6;     // buffer / CBV: the view's byte size
inline constexpr uint32_t kWordTag = 7;       // kNativeTag | kind | flags | stride

inline constexpr uint32_t kNativeTag = 1u << 31;
inline constexpr uint32_t kKindShift = 24;
inline constexpr uint32_t kKindMask = 0xFu << kKindShift;
inline constexpr uint32_t kNativeKindBufRaw = 1u << kKindShift;        // RAW (ByteAddressBuffer) SRV/UAV
inline constexpr uint32_t kNativeKindBufStructured = 2u << kKindShift; // StructuredBuffer SRV/UAV
inline constexpr uint32_t kNativeKindBufTyped = 3u << kKindShift;      // typed Buffer<> SRV / RWBuffer<> UAV
inline constexpr uint32_t kNativeKindCbv = 4u << kKindShift;           // constant buffer view
inline constexpr uint32_t kNativeKindAs = 5u << kKindShift;            // ray-tracing acceleration structure SRV
inline constexpr uint32_t kFlagWritable = 1u << 23;                    // UAV (the SSBO / texel view is read-write)
// CBV: read through a persistent arena-window UBO. Raw / structured: read through the one persistent arena SSBO
// (FrameArena), w5 the view's byte offset in it. Either way the descriptor spans more than the view, so a shader
// bounds every access by w6 (native_binding.hlsli BufLoad / CbvLoad).
inline constexpr uint32_t kFlagArenaWindow = 1u << 22;
inline constexpr uint32_t kStrideMask = 0xFFFFu; // element stride in bytes (raw 4, structured stride, typed texel)

enum class SlotKind : uint8_t { Legacy = 0, BufRaw = 1, BufStructured = 2, BufTyped = 3, Cbv = 4, As = 5, Image = 15 };

inline constexpr bool is_native_tagged(const uint32_t* w) noexcept {
    return (w[kWordTag] & kNativeTag) != 0u;
}
// A texture slot (SRV or UAV, not null). Every CPU reader that used to test `(w4|w5|w6|w7) != 0` for "image" goes
// through here: native buffer slots set those words too.
inline constexpr bool slot_is_image(const uint32_t* w) noexcept {
    return !is_native_tagged(w) && (w[4] | w[5] | w[6] | w[7]) != 0u;
}
// A buffer-shaped slot (console V# in words 0..3): a native-tagged buffer/CBV/AS slot, or a legacy slot with words
// 4..7 zero (which includes the all-zero null descriptor).
inline constexpr bool slot_is_buffer(const uint32_t* w) noexcept {
    return is_native_tagged(w) || (w[4] | w[5] | w[6] | w[7]) == 0u;
}
// Diagnostic table walks have no per-slot shader declarations for unused slots.
// A buffer below 4 GiB has a zero high address word. Its format is not a type
// discriminator: use the V# TYPE bits, just as the capture survey does.
inline constexpr bool diagnostic_buffer_slot(const uint32_t* w) noexcept {
    return is_native_tagged(w) || (slot_is_buffer(w) && w[3] != 0 && (w[3] >> 30) == 0);
}
inline constexpr SlotKind slot_kind(const uint32_t* w) noexcept {
    if (is_native_tagged(w))
        return SlotKind((w[kWordTag] & kKindMask) >> kKindShift);
    return (w[4] | w[5] | w[6] | w[7]) ? SlotKind::Image : SlotKind::Legacy;
}

// The native words of one buffer-shaped slot (written into w4..w7 beside the console V#).
struct NativeSlotWords {
    uint32_t heap_index = 0; // w4
    uint32_t aux = 0;        // w5: texel index (typed), byte bias (raw / structured), dword bias (CBV)
    uint32_t bytes = 0;      // w6
    uint32_t tag = 0;        // w7 (0: legacy slot, nothing native written)
};

inline constexpr uint32_t buffer_tag(uint32_t kind_bits, bool writable, uint32_t stride,
                                     bool arena_window = false) noexcept {
    return kNativeTag | (kind_bits & kKindMask) | (writable ? kFlagWritable : 0u) |
           (arena_window ? kFlagArenaWindow : 0u) | (stride & kStrideMask);
}
// `aux`: the texel index of a typed view, else the view's byte bias inside its SSBO descriptor (for an arena view:
// its byte offset in the arena SSBO).
inline constexpr NativeSlotWords buffer_words(uint32_t ssbo_index, uint32_t aux, uint32_t bytes, uint32_t kind_bits,
                                              bool writable, uint32_t stride, bool arena_window = false) noexcept {
    return {ssbo_index, aux, bytes, buffer_tag(kind_bits, writable, stride, arena_window)};
}

// A raw or structured view lying wholly inside FrameArena's device range [arena_lo, arena_hi): its byte offset in the
// one arena SSBO (which starts at arena_lo). Transient per-draw views never get a descriptor of their own: FrameArena
// is never unmapped, so a pinned per-view descriptor would only accumulate until the SSBO partition is exhausted.
inline constexpr bool arena_buffer_offset(uint64_t arena_lo, uint64_t arena_hi, uint64_t address, uint64_t bytes,
                                          uint32_t& offset) noexcept {
    if (!bytes || arena_lo >= arena_hi || address < arena_lo || address >= arena_hi || bytes > arena_hi - address ||
        address - arena_lo > UINT32_MAX)
        return false;
    offset = uint32_t(address - arena_lo);
    return true;
}

// The descriptor range for a view of `bytes` at `address` under an offset alignment: it starts at the address rounded
// down to `align` (a power of two) and covers the bias plus the view, rounded up to whole dwords.
struct RebasedRange {
    uint64_t address = 0;
    uint64_t bytes = 0;
    uint32_t bias = 0; // bytes from `address` to the view's start (< align)
};
inline constexpr RebasedRange rebase_range(uint64_t address, uint64_t bytes, uint64_t align) noexcept {
    const uint64_t a = align ? align : 1u;
    const uint64_t bias = address & (a - 1u);
    return {address - bias, (bias + bytes + 3u) & ~uint64_t(3), uint32_t(bias)};
}
inline constexpr NativeSlotWords cbv_words(uint32_t ubo_index, uint32_t bias_dwords, uint32_t bytes,
                                           bool arena_window) noexcept {
    return {ubo_index, bias_dwords, bytes, kNativeTag | kNativeKindCbv | (arena_window ? kFlagArenaWindow : 0u)};
}
inline constexpr NativeSlotWords as_words(uint32_t tlas_element) noexcept {
    return {tlas_element, 0u, 0u, kNativeTag | kNativeKindAs};
}

// Decodes `(dev_va, byte_size)` from a native FrameArena-window buffer or CBV descriptor (`kNativeTag |
// kFlagArenaWindow` on `BufRaw`, `BufStructured`, or `Cbv`) when `BufferSlotTable` tracking was skipped. Fails closed
// on any non-arena, non-buffer/CBV, non-canonical bit 47, non-zero V# TYPE, zero-size, or overflowing descriptor.
inline constexpr bool decode_native_arena_window_bounds(const uint32_t* w, uint64_t& out_dev_va,
                                                        uint64_t& out_byte_size) noexcept {
    if (!w || !is_native_tagged(w) || (w[kWordTag] & kFlagArenaWindow) == 0u)
        return false;
    const SlotKind kind = slot_kind(w);
    if (kind != SlotKind::BufRaw && kind != SlotKind::BufStructured && kind != SlotKind::Cbv)
        return false;
    if ((w[3] >> 30) != 0u || (w[1] & 0x8000u) != 0u)
        return false;
    const uint64_t dev_va = uint64_t(w[0]) | (uint64_t(w[1] & 0xFFFFu) << 32);
    const uint64_t byte_size = uint64_t(w[kWordBytes]);
    if (!dev_va || !byte_size || byte_size > UINT64_MAX - dev_va)
        return false;
    out_dev_va = dev_va;
    out_byte_size = byte_size;
    return true;
}

// ---------------------------------------------------------------- image metadata (T# w5[31:30], SRV w6)
inline constexpr uint32_t kImgClassFloat = 0; // float / unorm / snorm / srgb / block-compressed / depth plane
inline constexpr uint32_t kImgClassSint = 1;
inline constexpr uint32_t kImgClassUint = 2;  // includes stencil planes
inline constexpr uint32_t kImgClassOther = 3; // reserved: never written today
inline constexpr uint32_t kImgClassW5Shift = 30;
inline constexpr uint32_t kImgClassW5Mask = 3u << kImgClassW5Shift;
inline constexpr uint32_t kImgMetaClassMask = 0x3u; // SRV w6 bits 1:0
inline constexpr uint32_t kImgMetaWidthShift = 2;   // SRV w6 bits 15:2: logical width - 1
inline constexpr uint32_t kImgMetaHeightShift = 16; // SRV w6 bits 29:16: logical height - 1
inline constexpr uint32_t kImgMetaExtentMask = 0x3FFFu;
inline constexpr uint32_t kImgMetaValid = 1u << 31; // set on every live SRV, so a 1x1 float meta is never 0

// The numeric class of a GFX10.3 image FORMAT (T# word 1 bits 28:20): the table the translator uses (emit.h
// kGfx10UintMask / kGfx10SintMask), so a native class always names the typed array stock translation would pick.
inline constexpr uint64_t kGfx10UintClassMask[5] = {0x5041020408140820ull, 0x920ull, 0x2234000ull, 0ull,
                                                    0x415555400ull};
inline constexpr uint64_t kGfx10SintClassMask[5] = {0xa082040810281040ull, 0x1240ull, 0ull, 0ull, 0x800000000ull};
inline constexpr uint32_t gfx10_format_numeric_class(uint32_t gfx10_format) noexcept {
    // Branchless (the image encoders run per view): banks 5..7 hold no integer format.
    const uint32_t fmt = gfx10_format & 0x1ffu;
    const uint32_t b = fmt >> 6u;
    const uint32_t k = fmt & 63u;
    const uint32_t bank = b < 5u ? b : 3u; // bank 3 has no integer format either
    const uint32_t is_uint = uint32_t(kGfx10UintClassMask[bank] >> k) & 1u;
    const uint32_t is_sint = uint32_t(kGfx10SintClassMask[bank] >> k) & 1u;
    return (is_uint << 1u) | (is_sint & ~is_uint);
}

inline constexpr uint32_t image_meta_word(uint32_t format_class, uint32_t width, uint32_t height) noexcept {
    return kImgMetaValid | (format_class & kImgMetaClassMask) |
           (((width - 1u) & kImgMetaExtentMask) << kImgMetaWidthShift) |
           (((height - 1u) & kImgMetaExtentMask) << kImgMetaHeightShift);
}
inline constexpr uint32_t image_meta_class(uint32_t meta) noexcept {
    return meta & kImgMetaClassMask;
}
inline constexpr uint32_t image_meta_width(uint32_t meta) noexcept {
    return ((meta >> kImgMetaWidthShift) & kImgMetaExtentMask) + 1u;
}
inline constexpr uint32_t image_meta_height(uint32_t meta) noexcept {
    return ((meta >> kImgMetaHeightShift) & kImgMetaExtentMask) + 1u;
}
// The R64 storage index (word 6) of an image UAV slot, 0 for anything else. Only a UAV (word 7 a storage index)
// carries one: an SRV's word 6 is its meta word, whose extent bits are not an index.
inline constexpr uint32_t kImageIndexMask = 0x7FFFFFu;
inline constexpr uint32_t image_uav_wide_index(const uint32_t* w) noexcept {
    return (slot_is_image(w) && (w[7] & kImageIndexMask) != 0u) ? (w[6] & kImageIndexMask) : 0u;
}

// ---------------------------------------------------------------- set 3 bindings (VK_EXT_descriptor_heap mappings)
// A pipeline is native-v1 as a whole: RootBinder pushes one root-argument form per bind point (heap index + offset
// for native-v1, device address for v1), so a graphics pipeline whose stages disagree would read root views in the
// wrong form. Every stage of a graphics pipeline is native-v1 or none is (checked at monolithic create and restore,
// and at GPL link across the pre-rasterization and fragment shader libraries); a stage's SPIR-V declaring set 3 and
// its translation saying `abi native-v1` must agree too.
inline constexpr uint32_t kNativeSet = 3;
inline constexpr uint32_t kSet3SsboBinding = 0;         // HEAP_WITH_CONSTANT_OFFSET @ SSBO partition
inline constexpr uint32_t kSet3UboBinding = 1;          // HEAP_WITH_CONSTANT_OFFSET @ UBO partition
inline constexpr uint32_t kSet3UniformTexelBinding = 2; // HEAP_WITH_CONSTANT_OFFSET @ uniform-texel partition
inline constexpr uint32_t kSet3StorageTexelBinding = 3; // HEAP_WITH_CONSTANT_OFFSET @ storage-texel partition
inline constexpr uint32_t kSet3HeapWordsBinding = 4;    // HEAP_WITH_PUSH_INDEX (push kHeapWordsIdxPushOffset) @ SSBO
inline constexpr uint32_t kSet3TlasSlotsBinding = 5;    // HEAP_WITH_CONSTANT_OFFSET: one fixed SSBO descriptor
inline constexpr uint32_t kSet3BindingCount = 6;

// Push data of a native-v1 pipeline: bytes 0..151 as for every pipeline (root_binding.h PushBuf), then the SSBO index
// of the bound resource heap's words (set 3 binding 4) at byte 176. Bytes 152..167 belong to the direct CBV/SSBO
// indirect bases (never mapped by a native-v1 pipeline) and 168..175 to the diagnostic heap-trace pointer
// (xlat/heap_trace.h), so byte 176 means one thing in every pipeline a command buffer runs.
inline constexpr uint32_t kHeapWordsIdxPushOffset = 176;
inline constexpr uint32_t kNativeAbiPushBytes = 180;

// A root view of a native-v1 pipeline (Set*RootConstantBufferView / SRV / UAV) takes its usual two argument dwords:
// dword 0 the heap index (a CBV's UBO index in 3/1, an SRV's or UAV's SSBO index in 3/0) and dword 1 the byte offset
// of the view's address inside that descriptor (a CBV's offset in its arena window; an SRV/UAV view's offset inside the
// SSBO descriptor that spans its whole owning buffer). Both 0: the null view. D3D12 root views carry no size: a root
// CBV reads at most to its descriptor's end (an arena window gives every root CBV at least kCbvWindowGuaranteedBytes,
// more than any constant buffer the game declares), a root SRV/UAV to its allocation's end.
inline constexpr uint32_t kRootViewIndexDword = 0;
inline constexpr uint32_t kRootViewOffsetDword = 1;

// ---------------------------------------------------------------- transient CBVs: persistent arena windows
// Per-draw CBVs (FrameArena: transient constant uploads through slot 17) must not write a descriptor per draw. The
// host keeps persistent 64 KiB UBO descriptors at a fixed stride over the arena's device range, made on first use;
// a CBV names the window below it plus its dword bias. With a 16-byte-aligned CBV address (the console encodes CBVs
// at 16-byte granularity) the bias r satisfies r <= kCbvWindowStride - kCbvAddressAlign, so every CBV of at most
// kCbvWindowGuaranteedBytes fits its window: r + bytes <= kCbvWindowBytes. A larger CBV (D3D12 allows 64 KiB) fits
// when its bias is small enough; otherwise the host gives it an exact UBO (counted: cbv_exact_fallbacks).
inline constexpr uint32_t kCbvWindowBytes = 65536;  // maxUniformBufferRange floor on every target
inline constexpr uint32_t kCbvWindowStride = 16384; // window count over a 185 MiB arena: 11,840 (UBO cap 57,344)
inline constexpr uint32_t kCbvAddressAlign = 16;
inline constexpr uint32_t kCbvWindowGuaranteedBytes = kCbvWindowBytes - kCbvWindowStride + kCbvAddressAlign;
static_assert(kCbvWindowStride % 256u == 0u, "window bases must meet every minUniformBufferOffsetAlignment (<= 256)");
static_assert(kCbvWindowStride <= kCbvWindowBytes, "consecutive windows must overlap or touch");
static_assert(kCbvWindowGuaranteedBytes == 49168u);

struct CbvWindowPlacement {
    uint32_t index = 0;       // window k: base = arena_lo + k * kCbvWindowStride
    uint64_t base = 0;        // device address of the window's first byte
    uint32_t range = 0;       // the window descriptor's byte range (short at the arena's end)
    uint32_t bias_dwords = 0; // (address - base) / 4
};

// Places the CBV [address, address + bytes) in its arena window. False when it lies outside [arena_lo, arena_hi), is
// not kCbvAddressAlign-aligned relative to arena_lo, is empty or larger than a window, or does not fit its window
// (then the caller makes an exact UBO).
inline constexpr bool place_cbv_in_window(uint64_t arena_lo, uint64_t arena_hi, uint64_t address, uint64_t bytes,
                                          CbvWindowPlacement& out) noexcept {
    if (!bytes || bytes > kCbvWindowBytes || arena_lo >= arena_hi || address < arena_lo || address >= arena_hi ||
        bytes > arena_hi - address || ((address - arena_lo) % kCbvAddressAlign) != 0u)
        return false;
    const uint64_t rel = address - arena_lo;
    const uint64_t k = rel / kCbvWindowStride;
    const uint64_t base = arena_lo + k * kCbvWindowStride;
    const uint64_t room = arena_hi - base;
    const uint64_t range = room < kCbvWindowBytes ? room : kCbvWindowBytes;
    if (address - base + bytes > range)
        return false;
    out.index = uint32_t(k);
    out.base = base;
    out.range = uint32_t(range);
    out.bias_dwords = uint32_t((address - base) >> 2);
    return true;
}
inline constexpr uint32_t cbv_window_count(uint64_t arena_lo, uint64_t arena_hi) noexcept {
    return arena_hi > arena_lo ? uint32_t((arena_hi - arena_lo + kCbvWindowStride - 1u) / kCbvWindowStride) : 0u;
}

// ---------------------------------------------------------------- TLAS slots (set 3 binding 5)
// The SSBO descriptor at 3/5 spans RtManager's TLAS slot buffer from its first byte, read as uint64_t elements. Slot i
// lives at byte kRtTlasSlotBaseOffset + 8 i (rt_tlas_table.h), so an AS slot's w4 is element 32 + i; element 0 lies in
// the buffer's zeroed reserved head and reads a null acceleration structure.
inline constexpr uint32_t tlas_element_of_slot_bda(uint64_t buffer_address, uint64_t slot_bda) noexcept {
    return (slot_bda > buffer_address && (slot_bda - buffer_address) % 8u == 0u)
               ? uint32_t((slot_bda - buffer_address) / 8u)
               : 0u;
}

} // namespace host::gfx::native_abi
