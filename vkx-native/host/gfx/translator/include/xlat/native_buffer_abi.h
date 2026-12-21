#pragma once

// Phase 2 shared contract between the host native-buffer descriptor heap (Rank 2: host/gfx) and the shader translator
// (Rank 1: host/gfx/translator). Pure C++ POD header with no Vulkan dependency so both targets include it directly.
//
// Binding layout (NEVER shifts shipped set 0/1/2 bindings 0..5 or push bytes 0..127):
//   set 0, binding 0  : image arrays (sampled + storage, stride = image_stride)          [existing]
//   set 1, binding 0  : sampler array (stride = sampler_stride)                          [existing]
//   set 2, binding 0-4: table UBOs 0..2, sampler heap UBO, root table UBO (push 80..119) [existing]
//   set 2, binding 5  : DiagHeader UBO (indirect via push 120 + 0; fault ring only)     [existing]
//   set 2, binding 6  : retired (was the guest-VA-keyed RtTlasTable); the host maps nothing here
//   set 2, binding 7  : Native bounded StorageBuffer runtime array (heap partition, stride = buffer_stride)
//   set 2, binding 8  : Native bounded UniformTexelBuffer runtime array (heap partition, stride = image_stride)
//   set 2, binding 9  : Native bounded StorageTexelBuffer runtime array (heap partition, stride = image_stride)
//   set 2, binding 10 : Immutable per-draw/dispatch NativeBufferWitnessTable UBO (PUSH_ADDRESS at push byte 136)
//
// Push data layout (VK_EXT_descriptor_heap, maxPushDataSize >= 256 B on RTX 5080 / RADV / llvmpipe):
//   bytes   0.. 63 : ParameterBlock (res_base, smp_base, args[12])                       [existing]
//   bytes  64.. 79 : dispatch[4]                                                         [existing]
//   bytes  80..119 : table_addr[5]                                                       [existing]
//   bytes 120..127 : diag_word (DiagHeader indirect selector VA)                         [existing]
//   bytes 128..135 : zero_span_addr (immutable 64 KiB read-only zero sink BDA; 0 = unsupported shell)
//   bytes 136..143 : witness_table_addr (device address of immutable NativeBufferWitnessTable for set 2 binding 10)
//   bytes 144..151 : quad_sample_mask (64-bit 2x2 quad sample mask from OMSetSampleMaskX; default ~0ull)
//
// Safety contract:
//   - Words 0..3 of a guest-visible 32-byte buffer slot are the console V#, which is all this ABI reads. Words 4..7 are
//     0 on a console slot or carry the native binding ABI's heap handles (host gfx/native_binding_abi.h: w7 bit 31
//     set), which this ABI never reads.
//   - Index 0 of bindings 7, 8, and 9 is always a valid typed nullDescriptor of that exact VkDescriptorType.
//   - A shader using a witness entry MUST compare all four live SSA V# words (vsharp[0..3]) against the witness entry,
//     check slot_index != 0 and slot_index < capacity, and verify kind/flags; any mismatch or missing entry falls back
//     to exact BDA lowering with zero false hits.
//   - Zero-span loads MUST select the final chunk address so an offset can never escape the 64 KiB read-only zero sink.
//     Never redirect stores or atomics to zero_span_addr.

#include <cstddef>
#include <cstdint>
#include <optional>

namespace xlat::native_buf {

inline constexpr uint32_t kNativeBufferAbiVersion = 1;

// Descriptor set and binding numbers (set 2, unused bindings >= 7; shipped 0..6 unchanged).
inline constexpr uint32_t kNativeBufferSet = 2;
inline constexpr uint32_t kNativeStorageBufferBinding = 7;
inline constexpr uint32_t kNativeUniformTexelBufferBinding = 8;
inline constexpr uint32_t kNativeStorageTexelBufferBinding = 9;
inline constexpr uint32_t kNativeBufferWitnessTableBinding = 10;
// Direct-root CBV Uniform Buffer bindings (set 2, bindings 11..26; shipped 0..10 unchanged).
// When `declared_bytes <= kCbvUboMaxBytes - kCbvUboMaxDeltaBytes`, the host rounds 16B-aligned CBV VAs down to
// `kCbvUboBaseAlignBytes` (256 B, satisfying every Vulkan GPU's minUniformBufferOffsetAlignment <= 256, including
// RTX 5080's 64 B), the translator pads the Uniform array by +kCbvUboMaxDeltaBytes (+240 B), and shaders add the
// uniform dword bias `(w0 >> 2) & kCbvUboBiasMask` (0..60 dwords = 0..240 B).
inline constexpr uint32_t kCbvUboBaseBinding = 11;
inline constexpr uint32_t kMaxCbvUboSlots = 16;
inline constexpr uint32_t kCbvUboMaxBytes = 65536u; // RTX 5080 maxUniformBufferRange (64 KiB)
inline constexpr uint32_t kCbvUboBaseAlignBytes = 256u;
inline constexpr uint32_t kCbvUboMaxDeltaBytes = kCbvUboBaseAlignBytes - 16u;  // 240 B max bias for 16B-aligned CBVs
inline constexpr uint32_t kCbvUboBiasMask = (kCbvUboBaseAlignBytes >> 2) - 1u; // 63 (dword mask within 256 B window)
// Direct-root Buffer -> StorageBuffer (SSBO) bindings (set 2, bindings 27..50; shipped 0..26 unchanged).
//
// Host binding contract for Description::buf_ssbo_slots (mirrors CbvUboSlot -> fallback_pgo):
//   - Device must support VK_EXT_robustness2 (robustBufferAccess2 + nullDescriptor) with
//     minStorageBufferOffsetAlignment <= kBufSsboBaseAlign (16 B on RTX 5080 / llvmpipe, 4 B on RADV).
//   - For each active slot, the host decodes V# words (w0..w3) from table[root_table] at
//     (P[root_dword_origin] & 63) + byte_offset:
//       dev_va   = addr48_sign_ext(w0, w1)
//       stride   = (w1 >> 16) & 0x3fff
//       oob_mode = (w3 >> 28) & 3
//       byte_extent follows DirectSsboBounds below. Scalar accesses ignore OOB_SELECT; vector accesses must
//       fit the live mode's index and intra-element bounds.
//   - Bindable in-place without staging copies iff:
//       1) byte_extent == 0 (bind VK_NULL_HANDLE nullDescriptor), OR
//       2) (dev_va & 3) == 0 (4-byte-aligned base; the host rounds down to aligned_va = dev_va & ~15 and binds
//          range = (((dev_va & 15) + byte_extent + 3) & ~3), while the shader adds base_dw_delta = (w0 >> 2) & 3),
//       3) range <= VkPhysicalDeviceLimits::maxStorageBufferRange and [aligned_va, aligned_va + range) lies within a
//          single contiguous VkBuffer (not a split span),
//       4) the live mode and stride satisfy the slot's bounds contract,
//       5) if slot.requires_stride_align4 is true, (stride & 3) == 0.
//   - If any active slot fails (1)-(5), the host binds the non-SSBO fallback pipeline for that dispatch/draw.
//   - Read-only aliasing contract: distinct direct-root read-only slots (writable == false, NonWritable in SPIR-V)
//     rely on DXC's default no-alias assumption (without -res-may-alias) that a read-only binding does not alias a
//     written UAV in the same dispatch/draw; dynamically-indexed descriptor-heap writes are not tracked statically.
//     Any slot touched by any live direct-root BufStore, BufStoreFmt, or BufAtomic is never marked NonWritable.
inline constexpr uint32_t kBufSsboBaseBinding = 27;
inline constexpr uint32_t kMaxBufSsboSlots = 24;
inline constexpr uint32_t kBufSsboBaseAlign = 16u;

// Direct bindings serve scalar loads, vector accesses, or both. Vector mode 1 checks the index only;
// the last record may legally be read past its stride. The host needs the largest end of an access
// within a record before it can represent that mode with a records * stride storage-buffer view.
struct DirectSsboBounds {
    static constexpr uint16_t kUnbounded = 0x4000; // larger than every 14-bit V# stride
    uint16_t vector_end = kUnbounded;              // 0 for a scalar-only binding
    bool scalar_reads = true;
    bool indexed =
        false; // true when any vector access uses non-zero bidx with dynamic stride (rejects mode 3 stride!=0)
    constexpr bool operator==(const DirectSsboBounds&) const = default;

    // A scalar read consumes complete dwords only. With robustStorageBufferAccessSizeAlignment <= 4,
    // binding exactly those dwords makes the device return zero for every missing component.
    constexpr std::optional<uint64_t> byte_extent(uint32_t records, uint32_t stride, uint32_t mode) const noexcept {
        if (!records)
            return 0;
        const uint64_t scalar_bytes = uint64_t(records) * (stride ? stride : 1u);
        if (vector_end == 0)
            return scalar_bytes & ~uint64_t(3);
        if (!scalar_reads && mode == 0u && stride == 0u)
            return 0;
        if (mode == 2u || (mode != 3u && stride == 0u) || (mode == 1u && stride < vector_end) ||
            (indexed && mode == 3u && stride != 0u))
            return std::nullopt;
        const uint64_t vector_bytes = mode == 3u ? records : uint64_t(records) * stride;
        // Both instruction classes share this view. An unaligned vector may need the partial last
        // dword, whereas scalar reads must see zero there. Retain the generic pipeline on a mismatch.
        if (scalar_reads && (vector_bytes != scalar_bytes || (scalar_bytes & 3u)))
            return std::nullopt;
        return vector_bytes;
    }
};

// Push-data byte offsets (bytes 0..143 unchanged).
inline constexpr uint32_t kZeroSpanPushOffset = 128;
inline constexpr uint32_t kNativeBufferWitnessPushOffset = 136;
inline constexpr uint32_t kQuadSampleMaskPushOffset = 144;
inline constexpr uint32_t kPushDataBytes = 152;
// Guaranteed immutable readable zero bytes at zero_span_addr when non-zero (backed by SafePage::zero_span_address()).
inline constexpr uint32_t kZeroSpanMinBytes = 64u * 1024u;

// Descriptor view kind encoded in NativeBufferWitnessEntry::flags bits [3:0].
enum class ViewKind : uint8_t {
    None = 0,
    StorageBufferReadOnly = 1,  // set 2 binding 7 (read-only SSBO: CBV / raw / structured / dword SRV)
    StorageBufferReadWrite = 2, // set 2 binding 7 (read-write SSBO: raw / structured / dword UAV)
    UniformTexelBuffer = 3,     // set 2 binding 8 (OpTypeImage Dim=Buffer Sampled=1: typed SRV)
    StorageTexelBuffer = 4,     // set 2 binding 9 (OpTypeImage Dim=Buffer Sampled=2: typed UAV)
};

// Bit layout of NativeBufferWitnessEntry::flags.
inline constexpr uint32_t kWitnessKindMask = 0xFu;
inline constexpr uint32_t kWitnessTableSlotShift = 4u;
inline constexpr uint32_t kWitnessTableSlotMask = 0xFu << kWitnessTableSlotShift;
inline constexpr uint32_t kWitnessTableSlotRoot = 0xFu; // root view rather than direct table 0..2
inline constexpr uint32_t kWitnessGfx10FmtShift = 8u;
inline constexpr uint32_t kWitnessGfx10FmtMask = 0xFFu << kWitnessGfx10FmtShift;
inline constexpr uint32_t kWitnessFlagExactDwordExtent = 1u << 16; // byte extent is exact multiple of 4
inline constexpr uint32_t kWitnessFlagIdentitySwizzle = 1u << 17;  // XYZW dst_sel (no channel remap needed)
inline constexpr uint32_t kWitnessFlagSingleSpan = 1u << 18;       // proven backed by one live VkBuffer span
inline constexpr uint32_t kWitnessFlagReadOnly = 1u << 19;         // read-only view (RBA2 OOB zero without self-write)

inline constexpr uint32_t pack_witness_flags(ViewKind kind, uint32_t table_slot, uint32_t gfx10_format,
                                             uint32_t extra_flags) noexcept {
    return (uint32_t(kind) & kWitnessKindMask) | ((table_slot & 0xFu) << kWitnessTableSlotShift) |
           ((gfx10_format & 0xFFu) << kWitnessGfx10FmtShift) | (extra_flags & ~0xFFFFu);
}

inline constexpr ViewKind unpack_witness_kind(uint32_t flags) noexcept {
    return static_cast<ViewKind>(flags & kWitnessKindMask);
}

inline constexpr uint32_t unpack_witness_table_slot(uint32_t flags) noexcept {
    return (flags & kWitnessTableSlotMask) >> kWitnessTableSlotShift;
}

inline constexpr uint32_t unpack_witness_gfx10_format(uint32_t flags) noexcept {
    return (flags & kWitnessGfx10FmtMask) >> kWitnessGfx10FmtShift;
}

// One 32-byte candidate descriptor witness in set 2 binding 10 (scalar UBO layout).
struct NativeBufferWitnessEntry {
    uint32_t vsharp[4] = {};     // +0..15: exact 128-bit GFX10.3 V# (SQ_BUF_RSRC_WORD0..3) to match live SSA
    uint32_t slot_index = 0;     // +16: descriptor index in binding 7, 8, or 9 (0 = null / miss)
    uint32_t flags = 0;          // +20: packed ViewKind, table_slot, gfx10_format, kWitnessFlag*
    uint32_t table_byte_off = 0; // +24: byte offset from table base (for direct-table slot attribution)
    uint32_t elem_count = 0;     // +28: bounded element count (dwords for SSBO, texels for texel buffer)
};
static_assert(sizeof(NativeBufferWitnessEntry) == 32);
static_assert(offsetof(NativeBufferWitnessEntry, vsharp) == 0);
static_assert(offsetof(NativeBufferWitnessEntry, slot_index) == 16);
static_assert(offsetof(NativeBufferWitnessEntry, flags) == 20);
static_assert(offsetof(NativeBufferWitnessEntry, table_byte_off) == 24);
static_assert(offsetof(NativeBufferWitnessEntry, elem_count) == 28);

inline constexpr uint32_t kNativeBufferWitnessMaxEntries = 64;
inline constexpr uint32_t kNativeBufferWitnessHeaderBytes = 32;

// Immutable per-draw/dispatch witness table bound at set 2 binding 10 (scalar UBO layout).
// Header (32 B) + up to 64 entries (2,048 B) = 2,080 B (well within 64 KiB maxUniformBufferRange).
struct NativeBufferWitnessTable {
    uint32_t count = 0;           // +0: valid entries in entries[0..count)
    uint32_t mapping_gen = 0;     // +4: host GpuMemory mapping/unmap generation at publication time
    uint32_t ssbo_capacity = 0;   // +8: live slot bound for set 2 binding 7
    uint32_t utexel_capacity = 0; // +12: live slot bound for set 2 binding 8
    uint32_t stexel_capacity = 0; // +16: live slot bound for set 2 binding 9
    uint32_t table_mask = 0;      // +20: bit t set if table t (0..2) has >= 1 candidate entry
    uint32_t reserved[2] = {};    // +24..31: zero
    NativeBufferWitnessEntry entries[kNativeBufferWitnessMaxEntries] = {};
};
static_assert(sizeof(NativeBufferWitnessTable) ==
              kNativeBufferWitnessHeaderBytes + sizeof(NativeBufferWitnessEntry) * kNativeBufferWitnessMaxEntries);

// Exact 128-bit V# + kind + bounds witness match (mirrors the shader-side check).
inline constexpr bool witness_entry_matches(const NativeBufferWitnessEntry& e, const uint32_t live_vsharp[4],
                                            ViewKind want_kind, uint32_t capacity) noexcept {
    return e.slot_index != 0 && e.slot_index < capacity && unpack_witness_kind(e.flags) == want_kind &&
           e.vsharp[0] == live_vsharp[0] && e.vsharp[1] == live_vsharp[1] && e.vsharp[2] == live_vsharp[2] &&
           e.vsharp[3] == live_vsharp[3];
}

// Per-slot access bits for DeclaredBufferSlot::access_flags (0 = unspecified/conservative read+write).
inline constexpr uint16_t kDeclaredBufferAccessRead = 1u << 0;
inline constexpr uint16_t kDeclaredBufferAccessWrite = 1u << 1;

// One declared direct-table buffer access site a translated program wants staged into NativeBufferWitnessTable.
struct DeclaredBufferSlot {
    uint8_t table_slot = 0;              // 0..2 for tables 0..2
    ViewKind want_kind = ViewKind::None; // desired native descriptor class
    uint16_t access_flags = 0;           // bitmask of kDeclaredBufferAccess{Read,Write}; 0 => conservative R|W
    uint32_t byte_offset = 0;            // byte offset from the table base (32-byte slot multiple)
    bool operator==(const DeclaredBufferSlot&) const = default;
};

// Device capability & alignment facts for native buffer descriptors (populated by vk_init.cpp and descriptor_heap.cpp).
struct NativeBufferCaps {
    bool robust_buffer_access = false;
    bool robust_buffer_access2 = false;
    bool null_descriptor = false;
    bool storage_buffer_nonuniform = false;
    bool uniform_texel_dynamic = false;
    bool uniform_texel_nonuniform = false;
    bool storage_texel_dynamic = false;
    bool storage_texel_nonuniform = false;
    bool uniform_texel_single_texel_alignment = false;
    bool storage_texel_single_texel_alignment = false;
    uint32_t robust_storage_buffer_alignment = 0; // VkPhysicalDeviceRobustness2PropertiesKHR
    uint32_t robust_uniform_buffer_alignment = 0; // VkPhysicalDeviceRobustness2PropertiesKHR
    uint32_t min_storage_buffer_offset_alignment = 0;
    uint32_t min_texel_buffer_offset_alignment = 0;
    uint32_t uniform_texel_offset_alignment = 0; // VkPhysicalDeviceVulkan13Properties
    uint32_t storage_texel_offset_alignment = 0; // VkPhysicalDeviceVulkan13Properties
    uint32_t max_texel_buffer_elements = 0;
    uint32_t max_storage_buffer_range = 0;
    uint32_t buffer_descriptor_stride = 0;
    uint32_t texel_descriptor_stride = 0;
    uint32_t storage_buffer_capacity = 0;
    uint32_t uniform_texel_capacity = 0;
    uint32_t storage_texel_capacity = 0;
    uint32_t max_push_data_size = 0;

    constexpr bool supports_zero_span() const noexcept { return max_push_data_size >= kPushDataBytes; }
    constexpr bool supports_native_ssbo() const noexcept {
        return robust_buffer_access && robust_buffer_access2 && null_descriptor && storage_buffer_nonuniform &&
               storage_buffer_capacity > 1 && max_push_data_size >= kPushDataBytes &&
               robust_storage_buffer_alignment > 0 && robust_storage_buffer_alignment <= 4u;
    }
    constexpr bool supports_native_uniform_texel() const noexcept {
        return robust_buffer_access && robust_buffer_access2 && null_descriptor && uniform_texel_dynamic &&
               uniform_texel_nonuniform && uniform_texel_capacity > 1 && max_push_data_size >= kPushDataBytes &&
               max_texel_buffer_elements > 0;
    }
    constexpr bool supports_native_storage_texel() const noexcept {
        return robust_buffer_access && robust_buffer_access2 && null_descriptor && storage_texel_dynamic &&
               storage_texel_nonuniform && storage_texel_capacity > 1 && max_push_data_size >= kPushDataBytes &&
               max_texel_buffer_elements > 0;
    }
    bool operator==(const NativeBufferCaps&) const = default;
};

// Effective Vulkan texel-buffer byte offset alignment per Vulkan 1.3 / VK_EXT_texel_buffer_alignment rules,
// including the three-component format rule (e.g. R32G32B32_SFLOAT: 12-byte texel, 4-byte component).
inline constexpr uint32_t effective_texel_buffer_alignment(uint32_t texel_bytes, bool three_component,
                                                           uint32_t prop_align, uint32_t legacy_min_align,
                                                           bool single_texel_alignment) noexcept {
    const uint32_t base_align = prop_align ? prop_align : (legacy_min_align ? legacy_min_align : 1u);
    if (texel_bytes == 0)
        return 0;
    if (single_texel_alignment) {
        const uint32_t elem_align = three_component ? (texel_bytes / 3u) : texel_bytes;
        if (elem_align == 0)
            return 0;
        return elem_align < base_align ? elem_align : base_align;
    }
    // Without single-texel alignment: must be a multiple of base_align (and texel_bytes for whole-texel access).
    // Compute lcm(base_align, texel_bytes).
    uint32_t a = base_align, b = texel_bytes;
    while (b != 0) {
        const uint32_t t = a % b;
        a = b;
        b = t;
    }
    return (base_align / a) * texel_bytes;
}

} // namespace xlat::native_buf

namespace xlat::batched_cs {

// Unbarriered same-PSO compute dispatch instancing ABI. The runtime selects it for eligible batches.
// Replaces push bytes 16..31 (normally args[0..3]) with {u64 inst_table_bda, u64 wg_map_bda} while keeping
// push bytes 0..15 (res_base, smp_base), 120..127 (range_word / safe_addr), and 128..135 (zero_span_addr) intact.
inline constexpr uint32_t kPushInstTableOffset = 16;
inline constexpr uint32_t kPushWgMapOffset = 24;
inline constexpr uint32_t kInstanceStrideBytes = 128;
inline constexpr uint32_t kInstanceArgsOffset = 16;     // args[0..11] mirror ParameterBlock
inline constexpr uint32_t kInstanceDispatchOffset = 64; // Slot-80 thread counts (0 for group dispatches)
inline constexpr uint32_t kInstanceNumWgOffset = 80;    // {gx, gy, gz, wave_groups}
inline constexpr uint32_t kMinRunLength = 4;
inline constexpr uint32_t kMaxInstancesPerRun = 512;   // 512 * 128 B = 64 KiB (one RootTableArena chunk)
inline constexpr uint32_t kMaxWorkgroupsPerRun = 8192; // 8192 * 8 B = 64 KiB (one RootTableArena chunk)
inline constexpr uint32_t kMaxWorkgroupDim = 65535;    // uint16_t wg_x/wg_y/wg_z limit in WgMapEntry

// 8-byte workgroup-to-instance mapping entry (wg_map[WorkgroupId.x]):
// word0 = inst_idx | (wg_x << 16), word1 = wg_y | (wg_z << 16).
// Zero wasted early-exit workgroups even when (gx, gy, gz) varies across instances in the run.
struct alignas(8) WgMapEntry {
    uint16_t inst_idx = 0;
    uint16_t wg_x = 0;
    uint16_t wg_y = 0;
    uint16_t wg_z = 0;
};
static_assert(sizeof(WgMapEntry) == 8);
static_assert(offsetof(WgMapEntry, inst_idx) == 0);
static_assert(offsetof(WgMapEntry, wg_x) == 2);
static_assert(offsetof(WgMapEntry, wg_y) == 4);
static_assert(offsetof(WgMapEntry, wg_z) == 6);

// 128-byte per-instance root parameter record (inst_table[inst_idx] in RootTableArena).
struct alignas(64) InstanceRecord {
    uint64_t res_base = 0;     // +0
    uint64_t smp_base = 0;     // +8
    uint32_t args[12] = {};    // +16  (guest root arguments P[0..11])
    uint32_t dispatch[4] = {}; // +64  (Slot-80 thread counts; 0 when counting groups)
    uint32_t num_wg[4] = {};   // +80  (console gx, gy, gz, wave_groups)
    uint32_t reserved[8] = {}; // +96  (pad to 128 B)
};
static_assert(sizeof(InstanceRecord) == kInstanceStrideBytes);
static_assert(offsetof(InstanceRecord, args) == kInstanceArgsOffset);
static_assert(offsetof(InstanceRecord, dispatch) == kInstanceDispatchOffset);
static_assert(offsetof(InstanceRecord, num_wg) == kInstanceNumWgOffset);

} // namespace xlat::batched_cs
