#include "diag/diag.h"
#include "gfx/d3d12_pipelines_internal.h"
#include "loader/import_registry.h"

namespace host::gfx::pipeline_detail {

namespace {

// Sidecar format version 2 (P7): guarantees literal-sampler recipes were recorded on translation-cache hits too.
// v1 sidecars with no specialisation constants remain valid; any v1 sidecar carrying specialisation constants is
// rejected so binaries that hit the translation cache (fully or partially in multi-stage PR) rebuild with a complete
// sampler mapping.
// Sidecar format version 3 (Phase 2B): appends declared native-buffer witness slots after literal-sampler recipes.
// Sidecars >= v2 append a 1-byte PipelineRtUse flag (0=NoRt, 1=UsesRt, 2=Unknown); legacy v2 sidecars without the
// trailing byte decode conservatively as PipelineRtUse::Unknown so existing warm stores stay hot.
// Sidecar format version 4 (Stage 6C): appends canonical image-class slot recipes and applied specialization facts
// when non-empty; generic pipelines with empty PGO metadata still write v2/v3 unchanged.
// Sidecar format version 5 (Stage 2A-2): additionally appends buffer_meta_slots, image_meta_slots, root_buffer_meta,
// and root_image_meta; v2/v3/v4 sidecars decode cleanly and trigger one-time lazy backfill upgrade to v5 when PGO is
// on.
constexpr uint8_t kSidecarVersion = 5;
// Marks the optional fragment-library input-word section after rt_use ('IWD1').
constexpr uint32_t kFsInputWordsTag = 0x31445749u;
constexpr uint32_t kCbvUboSlotsTag = 0x43425655u;       // "CBVU"
constexpr uint32_t kMemAccessFlagsTag = 0x4d414343u;    // "MACC"
constexpr uint32_t kBufSsboSlotsTag = 0x42535342u;      // "BSSB"
constexpr uint32_t kSwBvhFallbackTag = 0x53574256u;     // "SWBV"
constexpr uint32_t kUserDataConstsTag = 0x55444346u;    // "UDCF"
constexpr uint32_t kNativeAbiTag = 0x4942414eu;         // "NABI": the program is native-v1 (native_binding_abi.h)
constexpr uint32_t kImageUseTag = 0x55474d49u;          // "IMGU": PipelineImageUse (0=NoImages, 1=UsesImages)
constexpr uint32_t kMeshIndirect3dTag = 0x4d334441u;    // "M3DA"
constexpr uint32_t kFsStockInputWordsTag = 0x4b545346u; // "FSTK"
constexpr uint32_t kMonoGfxSidecarMagic = 0x5846474du;  // "MGFX"
constexpr uint8_t kMonoGfxSidecarVersion = 2;

void write_spec(SidecarWriter& w, const std::vector<std::pair<uint32_t, uint32_t>>& spec) {
    w.put_u32(uint32_t(spec.size()));
    for (auto [id, v] : spec) {
        w.put_u32(id);
        w.put_u32(v);
    }
}
bool read_spec(SidecarReader& r, std::vector<std::pair<uint32_t, uint32_t>>& spec) {
    uint32_t n = 0;
    if (!r.get_u32(n) || n > 1024)
        return false;
    spec.resize(n);
    for (uint32_t i = 0; i < n; ++i)
        if (!r.get_u32(spec[i].first) || !r.get_u32(spec[i].second))
            return false;
    return true;
}

void write_samplers(SidecarWriter& w, const std::vector<RecordedLiteralSampler>& list) {
    w.put_u32(uint32_t(list.size()));
    for (const auto& s : list) {
        w.put_bytes(s.words, sizeof s.words);
        w.put_u32(s.index);
    }
}
bool read_samplers(SidecarReader& r, std::vector<RecordedLiteralSampler>& list) {
    uint32_t n = 0;
    if (!r.get_u32(n) || n > 256)
        return false;
    list.resize(n);
    for (uint32_t i = 0; i < n; ++i)
        if (!r.get_bytes(list[i].words, sizeof list[i].words) || !r.get_u32(list[i].index))
            return false;
    return true;
}

void write_buffer_slots(SidecarWriter& w, const std::vector<DeclaredBufferSlot>& list) {
    w.put_u32(uint32_t(list.size()));
    for (const DeclaredBufferSlot& s : list) {
        w.put_u8(s.table_slot);
        // Pack access_flags (Read/Write) into the unused upper nibble of the want_kind byte so older sidecars
        // (high nibble == 0) decode cleanly as conservative access_flags == 0.
        const uint8_t kind_and_flags = uint8_t((uint8_t(s.want_kind) & 0x0Fu) | ((s.access_flags & 0x0Fu) << 4u));
        w.put_u8(kind_and_flags);
        w.put_u32(s.byte_offset);
    }
}
bool read_buffer_slots(SidecarReader& r, std::vector<DeclaredBufferSlot>& list) {
    uint32_t n = 0;
    if (!r.get_u32(n) || n > kNativeBufferWitnessMaxEntries)
        return false;
    list.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        uint8_t kind_and_flags = 0;
        if (!r.get_u8(list[i].table_slot) || !r.get_u8(kind_and_flags) || !r.get_u32(list[i].byte_offset))
            return false;
        list[i].want_kind = static_cast<NativeBufferViewKind>(kind_and_flags & 0x0Fu);
        list[i].access_flags = uint16_t((kind_and_flags >> 4u) & 0x0Fu);
    }
    return true;
}

void write_image_class_slots(SidecarWriter& w, const std::vector<ImageClassSlotDesc>& list) {
    w.put_u32(uint32_t(list.size()));
    for (const ImageClassSlotDesc& s : list) {
        w.put_u8(uint8_t(s.stage));
        w.put_u8(s.root_table);
        w.put_u32(s.root_dword_origin);
        w.put_u32(s.word1_byte_offset);
        w.put_u8(s.access_flags);
        w.put_u8(s.applied_class_mask);
        w.put_u8(s.unique_origin ? 1u : 0u);
        w.put_u8(s.rule_version);
    }
}
bool read_image_class_slots(SidecarReader& r, std::vector<ImageClassSlotDesc>& list) {
    uint32_t n = 0;
    if (!r.get_u32(n) || n > 512)
        return false;
    list.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        uint8_t st = 0, uniq = 0;
        uint32_t dw = 0, off = 0;
        if (!r.get_u8(st) || !r.get_u8(list[i].root_table) || !r.get_u32(dw) || !r.get_u32(off) || dw > 0xffffu ||
            off > 0xffffu || !r.get_u8(list[i].access_flags) || !r.get_u8(list[i].applied_class_mask) ||
            !r.get_u8(uniq) || !r.get_u8(list[i].rule_version))
            return false;
        list[i].stage = static_cast<ProgramStage>(st);
        list[i].root_dword_origin = uint16_t(dw);
        list[i].word1_byte_offset = uint16_t(off);
        list[i].unique_origin = uniq != 0;
    }
    return true;
}

void write_buffer_meta_slots(SidecarWriter& w, const std::vector<BufferMetaSlotDesc>& list) {
    w.put_u32(uint32_t(list.size()));
    for (const BufferMetaSlotDesc& s : list) {
        w.put_u8(uint8_t(s.stage));
        w.put_u8(s.root_table);
        w.put_u8(s.used_fields_mask);
        w.put_u8(s.applied_fields_mask);
        w.put_u32(s.root_dword_origin);
        w.put_u32(s.byte_offset);
        w.put_u32(s.use_count);
        w.put_u8(s.required_base_align);
        w.put_u8(s.unique_origin ? 1u : 0u);
        w.put_u8(s.rule_version);
        w.put_u64(s.max_scalar_end_byte);
    }
}
bool read_buffer_meta_slots(SidecarReader& r, std::vector<BufferMetaSlotDesc>& list) {
    uint32_t n = 0;
    if (!r.get_u32(n) || n > 512)
        return false;
    list.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        uint8_t st = 0, uniq = 0;
        uint32_t dw = 0, off = 0, uses = 0;
        if (!r.get_u8(st) || !r.get_u8(list[i].root_table) || !r.get_u8(list[i].used_fields_mask) ||
            !r.get_u8(list[i].applied_fields_mask) || !r.get_u32(dw) || !r.get_u32(off) || !r.get_u32(uses) ||
            dw > 0xffffu || off > 0xffffu || uses > 0xffffu || !r.get_u8(list[i].required_base_align) ||
            !r.get_u8(uniq) || !r.get_u8(list[i].rule_version) || !r.get_u64(list[i].max_scalar_end_byte))
            return false;
        list[i].stage = static_cast<ProgramStage>(st);
        list[i].root_dword_origin = uint16_t(dw);
        list[i].byte_offset = uint16_t(off);
        list[i].use_count = uint16_t(uses);
        list[i].unique_origin = uniq != 0;
    }
    return true;
}

void write_image_meta_slots(SidecarWriter& w, const std::vector<ImageMetaSlotDesc>& list) {
    w.put_u32(uint32_t(list.size()));
    for (const ImageMetaSlotDesc& s : list) {
        w.put_u8(uint8_t(s.stage));
        w.put_u8(s.root_table);
        w.put_u8(s.used_fields_mask);
        w.put_u8(s.applied_fields_mask);
        w.put_u32(s.root_dword_origin);
        w.put_u32(s.byte_offset);
        w.put_u32(s.use_count);
        w.put_u8(s.applied_is_cube_array ? 1u : 0u);
        w.put_u8(s.applied_desc_type);
        w.put_u8(s.unique_origin ? 1u : 0u);
        w.put_u8(s.rule_version);
    }
}
bool read_image_meta_slots(SidecarReader& r, std::vector<ImageMetaSlotDesc>& list) {
    uint32_t n = 0;
    if (!r.get_u32(n) || n > 512)
        return false;
    list.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        uint8_t st = 0, cube = 0, uniq = 0;
        uint32_t dw = 0, off = 0, uses = 0;
        if (!r.get_u8(st) || !r.get_u8(list[i].root_table) || !r.get_u8(list[i].used_fields_mask) ||
            !r.get_u8(list[i].applied_fields_mask) || !r.get_u32(dw) || !r.get_u32(off) || !r.get_u32(uses) ||
            dw > 0xffffu || off > 0xffffu || uses > 0xffffu || !r.get_u8(cube) ||
            !r.get_u8(list[i].applied_desc_type) || !r.get_u8(uniq) || !r.get_u8(list[i].rule_version))
            return false;
        list[i].stage = static_cast<ProgramStage>(st);
        list[i].root_dword_origin = uint16_t(dw);
        list[i].byte_offset = uint16_t(off);
        list[i].use_count = uint16_t(uses);
        list[i].applied_is_cube_array = cube != 0;
        list[i].unique_origin = uniq != 0;
    }
    return true;
}

} // namespace

void merge_declared_buffer_slots(std::vector<DeclaredBufferSlot>& dst, const std::vector<DeclaredBufferSlot>& src) {
    for (const DeclaredBufferSlot& s : src) {
        bool found = false;
        for (DeclaredBufferSlot& d : dst) {
            if (d.table_slot == s.table_slot && d.byte_offset == s.byte_offset && d.want_kind == s.want_kind) {
                if (d.access_flags == 0u || s.access_flags == 0u)
                    d.access_flags = 0u;
                else
                    d.access_flags = uint16_t(d.access_flags | s.access_flags);
                found = true;
                break;
            }
        }
        if (!found && dst.size() < kNativeBufferWitnessMaxEntries)
            dst.push_back(s);
    }
}

void write_image_class_facts(SidecarWriter& w, const std::vector<ImageClassFact>& list) {
    w.put_u32(uint32_t(list.size()));
    for (const ImageClassFact& f : list) {
        w.put_u8(f.root_table);
        w.put_u32(f.word1_byte_offset);
        w.put_u8(f.class_mask);
        w.put_u32(f.root_dword);
    }
}
bool read_image_class_facts(SidecarReader& r, std::vector<ImageClassFact>& list) {
    uint32_t n = 0;
    if (!r.get_u32(n) || n > 512)
        return false;
    list.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t off = 0, dw = 0;
        if (!r.get_u8(list[i].root_table) || !r.get_u32(off) || !r.get_u8(list[i].class_mask) || !r.get_u32(dw) ||
            off > 0xffffu || dw > 0xffffu)
            return false;
        list[i].word1_byte_offset = uint16_t(off);
        list[i].root_dword = uint16_t(dw);
    }
    return true;
}

void write_buffer_meta_facts(SidecarWriter& w, const std::vector<BufferMetaFact>& list) {
    w.put_u32(uint32_t(list.size()));
    for (const BufferMetaFact& f : list) {
        w.put_u8(f.root_table);
        w.put_u8(f.field_mask);
        w.put_u32(f.byte_offset);
        w.put_u32(f.root_dword);
        w.put_u32(f.stride);
        w.put_u8(f.oob_mode);
        w.put_u8(f.format);
        w.put_u8(f.base_align);
        w.put_u64(f.scalar_extent_min);
    }
}
bool read_buffer_meta_facts(SidecarReader& r, std::vector<BufferMetaFact>& list) {
    uint32_t n = 0;
    if (!r.get_u32(n) || n > 512)
        return false;
    list.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t off = 0, dw = 0, stride = 0;
        if (!r.get_u8(list[i].root_table) || !r.get_u8(list[i].field_mask) || !r.get_u32(off) || !r.get_u32(dw) ||
            !r.get_u32(stride) || off > 0xffffu || dw > 0xffffu || stride > 0xffffu || !r.get_u8(list[i].oob_mode) ||
            !r.get_u8(list[i].format) || !r.get_u8(list[i].base_align) || !r.get_u64(list[i].scalar_extent_min))
            return false;
        list[i].byte_offset = uint16_t(off);
        list[i].root_dword = uint16_t(dw);
        list[i].stride = uint16_t(stride);
    }
    return true;
}

void write_image_meta_facts(SidecarWriter& w, const std::vector<ImageMetaFact>& list) {
    w.put_u32(uint32_t(list.size()));
    for (const ImageMetaFact& f : list) {
        w.put_u8(f.root_table);
        w.put_u8(f.field_mask);
        w.put_u32(f.byte_offset);
        w.put_u32(f.root_dword);
        w.put_u8(f.is_cube_array ? 1u : 0u);
        w.put_u8(f.desc_type);
    }
}
bool read_image_meta_facts(SidecarReader& r, std::vector<ImageMetaFact>& list) {
    uint32_t n = 0;
    if (!r.get_u32(n) || n > 512)
        return false;
    list.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t off = 0, dw = 0;
        uint8_t cube = 0;
        if (!r.get_u8(list[i].root_table) || !r.get_u8(list[i].field_mask) || !r.get_u32(off) || !r.get_u32(dw) ||
            off > 0xffffu || dw > 0xffffu || !r.get_u8(cube) || !r.get_u8(list[i].desc_type))
            return false;
        list[i].byte_offset = uint16_t(off);
        list[i].root_dword = uint16_t(dw);
        list[i].is_cube_array = cube != 0;
    }
    return true;
}

void write_user_data_const_facts(SidecarWriter& w, const std::vector<UserDataConstFact>& list) {
    w.put_u32(uint32_t(list.size()));
    for (const UserDataConstFact& f : list) {
        w.put_u32(f.root_dword);
        w.put_u32(f.known_mask);
        w.put_u32(f.known_value);
    }
}
bool read_user_data_const_facts(SidecarReader& r, std::vector<UserDataConstFact>& list) {
    uint32_t n = 0;
    if (!r.get_u32(n) || n > kMaxUserDataConstRootDword)
        return false;
    list.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        if (!r.get_u32(list[i].root_dword) || !r.get_u32(list[i].known_mask) || !r.get_u32(list[i].known_value) ||
            list[i].root_dword >= kMaxUserDataConstRootDword || list[i].known_mask == 0u)
            return false;
        list[i].known_value &= list[i].known_mask;
    }
    return true;
}

PgoStageRecipe recipe_from_translation(const ProgramTranslation& t) {
    return {t.image_class_slots, t.buffer_meta_slots, t.image_meta_slots};
}

void guard_sw_bvh_fallback_under_elision(VkDeviceContext* ctx, uint8_t sw_bvh_fallback, uint64_t prog_hash,
                                         uint32_t prog_id, const char* stage) {
    if (__builtin_expect(sw_bvh_fallback == 0 || !ctx || !ctx->rt_manager().elide_sw_bvh(), 1))
        return;
    DIAG_STOP(gpu_sw_bvh_fallback_under_elision, host::kUnimplementedExitCode,
              "stage=%s prog_hash=%#llx prog_id=%u bvh_intersect=%u tlas_header_load=%u", stage ? stage : "unknown",
              static_cast<unsigned long long>(prog_hash), prog_id, unsigned(sw_bvh_fallback & 1u),
              unsigned((sw_bvh_fallback >> 1u) & 1u));
}

void encode_compute_sidecar(const ComputeSidecar& s, SidecarWriter& w) {
    const bool has_pgo = s.has_pgo_section || !s.pgo_recipe.empty() || !s.pgo_facts.empty();
    const uint8_t ver = has_pgo ? kSidecarVersion : (s.declared_buffer_slots.empty() ? uint8_t(2) : uint8_t(3));
    w.put_u8(ver);
    for (uint32_t g : s.console_group)
        w.put_u32(g);
    w.put_u32(s.root_key);
    w.put_u8(uint8_t(s.launch));
    w.put_u8(s.reads_thread_counts ? 1 : 0);
    w.put_u8(s.full_subgroups ? 1 : 0);
    w.put_u32(s.required_subgroup_size);
    w.put_u32(s.program_id);
    write_spec(w, s.specialisation);
    write_samplers(w, s.samplers);
    if (ver >= 3)
        write_buffer_slots(w, s.declared_buffer_slots);
    if (ver >= 4) {
        write_image_class_slots(w, s.pgo_recipe.image_class_slots);
        write_image_class_facts(w, s.pgo_facts.image_classes);
    }
    if (ver >= 5) {
        write_buffer_meta_slots(w, s.pgo_recipe.buffer_meta_slots);
        write_image_meta_slots(w, s.pgo_recipe.image_meta_slots);
        write_buffer_meta_facts(w, s.pgo_facts.buffer_meta);
        write_image_meta_facts(w, s.pgo_facts.image_meta);
    }
    w.put_u8(static_cast<uint8_t>(s.rt_use));
    if (s.wave_groups > 1) // a trailing word only when used: every other sidecar keeps its bytes
        w.put_u32(s.wave_groups);
    if (s.mem_access_known) { // tagged trailing section when memory-access safety flags are known
        w.put_u32(kMemAccessFlagsTag);
        // Bit 0 is the retired legacy uses_range_table flag (always written as 0 for binary format compatibility).
        const uint8_t flags = (s.has_global_store ? 2u : 0u) | (s.all_addresses_from_descriptors ? 4u : 0u);
        w.put_u8(flags);
    }
    if (s.sw_bvh_fallback != 0) {
        w.put_u32(kSwBvhFallbackTag);
        w.put_u8(s.sw_bvh_fallback);
    }
    if (!s.pgo_facts.user_data_consts.empty()) {
        w.put_u32(kUserDataConstsTag);
        write_user_data_const_facts(w, s.pgo_facts.user_data_consts);
    }
    if (s.native_abi) {
        w.put_u32(kNativeAbiTag);
        w.put_u8(1);
    }
    if (s.image_use != PipelineImageUse::Unknown) {
        w.put_u32(kImageUseTag);
        w.put_u8(static_cast<uint8_t>(s.image_use));
    }
}
bool decode_compute_sidecar(const std::vector<uint8_t>& buf, ComputeSidecar& s) {
    SidecarReader r(buf.data(), buf.size());
    uint8_t ver = 0, launch = 0, rtc = 0, fs = 0;
    if (!r.get_u8(ver) || (ver < 1 || ver > kSidecarVersion))
        return false;
    for (uint32_t& g : s.console_group)
        if (!r.get_u32(g))
            return false;
    if (!r.get_u32(s.root_key) || !r.get_u8(launch) || !r.get_u8(rtc) || !r.get_u8(fs) ||
        !r.get_u32(s.required_subgroup_size) || !r.get_u32(s.program_id))
        return false;
    s.launch = launch == uint8_t(LaunchLayout::RootTableAddress) ? LaunchLayout::RootTableAddress
                                                                 : LaunchLayout::RootRegisters;
    s.reads_thread_counts = rtc != 0;
    s.full_subgroups = fs != 0;
    if (!read_spec(r, s.specialisation) || !read_samplers(r, s.samplers))
        return false;
    s.declared_buffer_slots.clear();
    if (ver >= 3 && !read_buffer_slots(r, s.declared_buffer_slots))
        return false;
    s.pgo_recipe = {};
    s.pgo_facts = {};
    s.has_pgo_section = (ver >= kSidecarVersion);
    if (ver >= 4 && (!read_image_class_slots(r, s.pgo_recipe.image_class_slots) ||
                     !read_image_class_facts(r, s.pgo_facts.image_classes)))
        return false;
    if (ver >= 5 &&
        (!read_buffer_meta_slots(r, s.pgo_recipe.buffer_meta_slots) ||
         !read_image_meta_slots(r, s.pgo_recipe.image_meta_slots) ||
         !read_buffer_meta_facts(r, s.pgo_facts.buffer_meta) || !read_image_meta_facts(r, s.pgo_facts.image_meta)))
        return false;
    s.rt_use = PipelineRtUse::Unknown;
    if (ver >= 2 && !r.eof()) {
        uint8_t rt_raw = 0;
        if (!r.get_u8(rt_raw) || rt_raw > static_cast<uint8_t>(PipelineRtUse::Unknown))
            return false;
        s.rt_use = static_cast<PipelineRtUse>(rt_raw);
    }
    s.wave_groups = 1;
    s.mem_access_known = false;
    s.has_global_store = true; // legacy sidecars without MACC tag fail closed
    s.all_addresses_from_descriptors = false;
    s.sw_bvh_fallback = 0;
    s.native_abi = false;
    s.image_use = PipelineImageUse::Unknown;
    bool saw_wg = false, saw_macc = false, saw_swbv = false, saw_udc = false, saw_m3da = false, saw_nabi = false,
         saw_imgu = false;
    while (ver >= 2 && !r.eof()) {
        uint32_t next_u32 = 0;
        if (!r.get_u32(next_u32))
            return false;
        if (next_u32 == kNativeAbiTag && !saw_nabi) {
            saw_nabi = true;
            uint8_t v = 0;
            if (!r.get_u8(v) || v != 1u)
                return false;
            s.native_abi = true;
        } else if (next_u32 == kImageUseTag && !saw_imgu) {
            saw_imgu = true;
            uint8_t v = 0;
            if (!r.get_u8(v) || v > static_cast<uint8_t>(PipelineImageUse::Unknown))
                return false;
            s.image_use = static_cast<PipelineImageUse>(v);
        } else if (next_u32 == kCbvUboSlotsTag || next_u32 == kBufSsboSlotsTag) {
            return false; // fail closed on legacy direct-buffer sidecars
        } else if (next_u32 == kMemAccessFlagsTag && !saw_macc) {
            saw_macc = true;
            uint8_t flags = 0;
            if (!r.get_u8(flags) || (flags & ~7u) != 0u)
                return false;
            s.mem_access_known = true;
            // Bit 0 was the legacy uses_range_table flag; if set on a pre-existing on-disk sidecar, fail closed.
            const bool legacy_range_table = (flags & 1u) != 0u;
            s.has_global_store = (flags & 2u) != 0u || legacy_range_table;
            s.all_addresses_from_descriptors = (flags & 4u) != 0u && !legacy_range_table;
        } else if (next_u32 == kSwBvhFallbackTag && !saw_swbv) {
            saw_swbv = true;
            uint8_t flags = 0;
            if (!r.get_u8(flags) || (flags & ~3u) != 0u)
                return false;
            s.sw_bvh_fallback = flags;
        } else if (next_u32 == kUserDataConstsTag && !saw_udc) {
            saw_udc = true;
            if (!read_user_data_const_facts(r, s.pgo_facts.user_data_consts))
                return false;
        } else if (next_u32 == kMeshIndirect3dTag && !saw_m3da) {
            saw_m3da = true; // legacy tag: skip so existing on-disk binary stores decode cleanly
        } else if (!saw_wg && !saw_macc && !saw_swbv && !saw_udc && !saw_m3da && !saw_nabi && !saw_imgu &&
                   next_u32 >= 2 && next_u32 <= 16) {
            saw_wg = true;
            s.wave_groups = next_u32;
        } else {
            return false;
        }
    }
    if (!r.eof())
        return false;
    if (ver == 1 && !s.specialisation.empty())
        return false;
    return true;
}

void encode_pr_sidecar(const PrSidecar& s, SidecarWriter& w) {
    const bool has_pgo = s.has_pgo_section || !s.pgo_recipe.empty() || !s.pgo_facts.empty();
    const uint8_t ver = has_pgo ? kSidecarVersion : (s.declared_buffer_slots.empty() ? uint8_t(2) : uint8_t(3));
    w.put_u8(ver);
    w.put_u32(s.root_key);
    w.put_u32(uint32_t(s.vs_inputs.size()));
    for (const StageElement& e : s.vs_inputs) {
        w.put_str(e.semantic);
        w.put_u32(e.semantic_index);
        w.put_u32(e.reg);
        w.put_u32(e.mask);
        w.put_u8(e.component_type);
        w.put_u32(e.location);
    }
    w.put_u32(uint32_t(s.stages.size()));
    for (const PrStageSidecar& st : s.stages) {
        w.put_u32(uint32_t(st.stage));
        w.put_u8(st.full_subgroups ? 1 : 0);
        w.put_u32(st.required_subgroup_size);
        w.put_u32(st.program_id);
        w.put_u64(st.program_hash);
        write_spec(w, st.specialisation);
    }
    write_samplers(w, s.samplers);
    if (ver >= 3)
        write_buffer_slots(w, s.declared_buffer_slots);
    if (ver >= 4) {
        write_image_class_slots(w, s.pgo_recipe.image_class_slots);
        write_image_class_facts(w, s.pgo_facts.image_classes);
    }
    if (ver >= 5) {
        write_buffer_meta_slots(w, s.pgo_recipe.buffer_meta_slots);
        write_image_meta_slots(w, s.pgo_recipe.image_meta_slots);
        write_buffer_meta_facts(w, s.pgo_facts.buffer_meta);
        write_image_meta_facts(w, s.pgo_facts.image_meta);
    }
    w.put_u8(static_cast<uint8_t>(s.rt_use));
    if (s.sw_bvh_fallback != 0) {
        w.put_u32(kSwBvhFallbackTag);
        w.put_u8(s.sw_bvh_fallback);
    }
    if (s.all_addresses_from_descriptors) {
        w.put_u32(kMemAccessFlagsTag);
        w.put_u8(4u);
    }
    if (!s.pgo_facts.user_data_consts.empty()) {
        w.put_u32(kUserDataConstsTag);
        write_user_data_const_facts(w, s.pgo_facts.user_data_consts);
    }
    uint8_t native_mask = 0;
    for (size_t i = 0; i < s.stages.size() && i < 8; ++i)
        native_mask |= s.stages[i].native_v1 ? uint8_t(1u << i) : uint8_t(0);
    if (native_mask) {
        w.put_u32(kNativeAbiTag);
        w.put_u8(native_mask);
    }
}
bool decode_pr_sidecar(const std::vector<uint8_t>& buf, PrSidecar& s) {
    SidecarReader r(buf.data(), buf.size());
    uint8_t ver = 0;
    if (!r.get_u8(ver) || (ver < 1 || ver > kSidecarVersion) || !r.get_u32(s.root_key))
        return false;
    uint32_t nin = 0;
    if (!r.get_u32(nin) || nin > 64)
        return false;
    s.vs_inputs.resize(nin);
    for (uint32_t i = 0; i < nin; ++i) {
        StageElement& e = s.vs_inputs[i];
        if (!r.get_str(e.semantic, 128) || !r.get_u32(e.semantic_index) || !r.get_u32(e.reg) || !r.get_u32(e.mask) ||
            !r.get_u8(e.component_type) || !r.get_u32(e.location))
            return false;
    }
    uint32_t nst = 0;
    if (!r.get_u32(nst) || nst == 0 || nst > 4)
        return false;
    s.stages.resize(nst);
    bool any_spec = false;
    for (uint32_t i = 0; i < nst; ++i) {
        uint32_t st_bits = 0;
        uint8_t fs = 0;
        if (!r.get_u32(st_bits) || !r.get_u8(fs) || !r.get_u32(s.stages[i].required_subgroup_size) ||
            !r.get_u32(s.stages[i].program_id) || !r.get_u64(s.stages[i].program_hash) ||
            !read_spec(r, s.stages[i].specialisation))
            return false;
        s.stages[i].stage = static_cast<VkShaderStageFlagBits>(st_bits);
        s.stages[i].full_subgroups = fs != 0;
        any_spec |= !s.stages[i].specialisation.empty();
    }
    if (!read_samplers(r, s.samplers))
        return false;
    s.declared_buffer_slots.clear();
    if (ver >= 3 && !read_buffer_slots(r, s.declared_buffer_slots))
        return false;
    s.pgo_recipe = {};
    s.pgo_facts = {};
    s.has_pgo_section = (ver >= kSidecarVersion);
    if (ver >= 4 && (!read_image_class_slots(r, s.pgo_recipe.image_class_slots) ||
                     !read_image_class_facts(r, s.pgo_facts.image_classes)))
        return false;
    if (ver >= 5 &&
        (!read_buffer_meta_slots(r, s.pgo_recipe.buffer_meta_slots) ||
         !read_image_meta_slots(r, s.pgo_recipe.image_meta_slots) ||
         !read_buffer_meta_facts(r, s.pgo_facts.buffer_meta) || !read_image_meta_facts(r, s.pgo_facts.image_meta)))
        return false;
    s.rt_use = PipelineRtUse::Unknown;
    if (ver >= 2 && !r.eof()) {
        uint8_t rt_raw = 0;
        if (!r.get_u8(rt_raw) || rt_raw > static_cast<uint8_t>(PipelineRtUse::Unknown))
            return false;
        s.rt_use = static_cast<PipelineRtUse>(rt_raw);
    }
    s.sw_bvh_fallback = 0;
    s.all_addresses_from_descriptors = false;
    bool saw_swbv = false, saw_macc = false, saw_udc = false, saw_nabi = false;
    while (ver >= 2 && !r.eof()) {
        uint32_t tag = 0;
        if (!r.get_u32(tag))
            return false;
        if (tag == kNativeAbiTag && !saw_nabi) {
            uint8_t mask = 0;
            if (!r.get_u8(mask) || !mask || (s.stages.size() < 8 && (mask >> s.stages.size()) != 0u))
                return false;
            for (size_t i = 0; i < s.stages.size() && i < 8; ++i)
                s.stages[i].native_v1 = ((mask >> i) & 1u) != 0u;
            saw_nabi = true;
        } else if (tag == kCbvUboSlotsTag || tag == kBufSsboSlotsTag) {
            return false; // fail closed on legacy direct-buffer sidecars
        } else if (tag == kSwBvhFallbackTag && !saw_swbv) {
            uint8_t flags = 0;
            if (!r.get_u8(flags) || (flags & ~3u) != 0u)
                return false;
            s.sw_bvh_fallback = flags;
            saw_swbv = true;
        } else if (tag == kMemAccessFlagsTag && !saw_macc) {
            uint8_t flags = 0;
            if (!r.get_u8(flags) || (flags & ~7u) != 0u)
                return false;
            s.all_addresses_from_descriptors = (flags & 4u) != 0u && (flags & 1u) == 0u;
            saw_macc = true;
        } else if (tag == kUserDataConstsTag && !saw_udc) {
            if (!read_user_data_const_facts(r, s.pgo_facts.user_data_consts))
                return false;
            saw_udc = true;
        } else {
            return false;
        }
    }
    if (!r.eof())
        return false;
    if (ver == 1 && any_spec)
        return false;
    return true;
}

void encode_fs_sidecar(const FsSidecar& s, SidecarWriter& w) {
    const bool has_pgo = s.has_pgo_section || !s.pgo_recipe.empty() || !s.pgo_facts.empty();
    const uint8_t ver = has_pgo ? kSidecarVersion : (s.declared_buffer_slots.empty() ? uint8_t(2) : uint8_t(3));
    w.put_u8(ver);
    w.put_u32(s.program_id);
    write_spec(w, s.specialisation);
    write_samplers(w, s.samplers);
    if (ver >= 3)
        write_buffer_slots(w, s.declared_buffer_slots);
    if (ver >= 4) {
        write_image_class_slots(w, s.pgo_recipe.image_class_slots);
        write_image_class_facts(w, s.pgo_facts.image_classes);
    }
    if (ver >= 5) {
        write_buffer_meta_slots(w, s.pgo_recipe.buffer_meta_slots);
        write_image_meta_slots(w, s.pgo_recipe.image_meta_slots);
        write_buffer_meta_facts(w, s.pgo_facts.buffer_meta);
        write_image_meta_facts(w, s.pgo_facts.image_meta);
    }
    w.put_u8(static_cast<uint8_t>(s.rt_use));
    if (s.has_input_words) { // tagged trailing words: every sidecar without them keeps its bytes
        w.put_u32(kFsInputWordsTag);
        w.put_u64(s.input_words.bits[0]);
        w.put_u64(s.input_words.bits[1]);
    }
    if (s.stock_input_words) {
        w.put_u32(kFsStockInputWordsTag);
        w.put_u64(s.stock_input_words->bits[0]);
        w.put_u64(s.stock_input_words->bits[1]);
    }
    if (s.sw_bvh_fallback != 0) {
        w.put_u32(kSwBvhFallbackTag);
        w.put_u8(s.sw_bvh_fallback);
    }
    if (s.all_addresses_from_descriptors) {
        w.put_u32(kMemAccessFlagsTag);
        w.put_u8(4u);
    }
    if (!s.pgo_facts.user_data_consts.empty()) {
        w.put_u32(kUserDataConstsTag);
        write_user_data_const_facts(w, s.pgo_facts.user_data_consts);
    }
    if (s.native_abi) {
        w.put_u32(kNativeAbiTag);
        w.put_u8(1);
    }
}
bool decode_fs_sidecar(const std::vector<uint8_t>& buf, FsSidecar& s) {
    SidecarReader r(buf.data(), buf.size());
    uint8_t ver = 0;
    if (!r.get_u8(ver) || (ver < 1 || ver > kSidecarVersion) || !r.get_u32(s.program_id))
        return false;
    if (!read_spec(r, s.specialisation) || !read_samplers(r, s.samplers))
        return false;
    s.declared_buffer_slots.clear();
    if (ver >= 3 && !read_buffer_slots(r, s.declared_buffer_slots))
        return false;
    s.pgo_recipe = {};
    s.pgo_facts = {};
    s.has_pgo_section = (ver >= kSidecarVersion);
    if (ver >= 4 && (!read_image_class_slots(r, s.pgo_recipe.image_class_slots) ||
                     !read_image_class_facts(r, s.pgo_facts.image_classes)))
        return false;
    if (ver >= 5 &&
        (!read_buffer_meta_slots(r, s.pgo_recipe.buffer_meta_slots) ||
         !read_image_meta_slots(r, s.pgo_recipe.image_meta_slots) ||
         !read_buffer_meta_facts(r, s.pgo_facts.buffer_meta) || !read_image_meta_facts(r, s.pgo_facts.image_meta)))
        return false;
    s.rt_use = PipelineRtUse::Unknown;
    if (ver >= 2 && !r.eof()) {
        uint8_t rt_raw = 0;
        if (!r.get_u8(rt_raw) || rt_raw > static_cast<uint8_t>(PipelineRtUse::Unknown))
            return false;
        s.rt_use = static_cast<PipelineRtUse>(rt_raw);
    }
    s.has_input_words = false;
    s.input_words = {};
    s.stock_input_words.reset();
    s.sw_bvh_fallback = 0;
    s.all_addresses_from_descriptors = false;
    s.native_abi = false;
    bool saw_swbv = false, saw_macc = false, saw_udc = false, saw_nabi = false;
    while (ver >= 2 && !r.eof()) {
        uint32_t tag = 0;
        if (!r.get_u32(tag))
            return false;
        if (tag == kNativeAbiTag && !saw_nabi) {
            uint8_t v = 0;
            if (!r.get_u8(v) || v != 1u)
                return false;
            s.native_abi = true;
            saw_nabi = true;
        } else if (tag == kFsInputWordsTag && !s.has_input_words) {
            if (!r.get_u64(s.input_words.bits[0]) || !r.get_u64(s.input_words.bits[1]))
                return false;
            s.has_input_words = true;
        } else if (tag == kFsStockInputWordsTag && !s.stock_input_words) {
            auto& words = s.stock_input_words.emplace();
            if (!r.get_u64(words.bits[0]) || !r.get_u64(words.bits[1]))
                return false;
        } else if (tag == kCbvUboSlotsTag || tag == kBufSsboSlotsTag) {
            return false; // fail closed on legacy direct-buffer sidecars
        } else if (tag == kSwBvhFallbackTag && !saw_swbv) {
            uint8_t flags = 0;
            if (!r.get_u8(flags) || (flags & ~3u) != 0u)
                return false;
            s.sw_bvh_fallback = flags;
            saw_swbv = true;
        } else if (tag == kMemAccessFlagsTag && !saw_macc) {
            uint8_t flags = 0;
            if (!r.get_u8(flags) || (flags & ~7u) != 0u)
                return false;
            s.all_addresses_from_descriptors = (flags & 4u) != 0u && (flags & 1u) == 0u;
            saw_macc = true;
        } else if (tag == kUserDataConstsTag && !saw_udc) {
            if (!read_user_data_const_facts(r, s.pgo_facts.user_data_consts))
                return false;
            saw_udc = true;
        } else {
            return false;
        }
    }
    if (!r.eof())
        return false;
    if (ver == 1 && !s.specialisation.empty())
        return false;
    return true;
}

void encode_mono_gfx_sidecar(const MonoGfxSidecar& s, SidecarWriter& w) {
    w.put_u32(kMonoGfxSidecarMagic);
    w.put_u8(kMonoGfxSidecarVersion);
    w.put_u32(s.root_key);
    w.put_u32(uint32_t(s.vs_inputs.size()));
    for (const StageElement& e : s.vs_inputs) {
        w.put_str(e.semantic);
        w.put_u32(e.semantic_index);
        w.put_u32(e.reg);
        w.put_u32(e.mask);
        w.put_u8(e.component_type);
        w.put_u32(e.location);
    }
    w.put_u32(uint32_t(s.stages.size()));
    for (const MonoGfxStageSidecar& st : s.stages) {
        w.put_u32(uint32_t(st.stage));
        const uint8_t flags = uint8_t((st.full_subgroups ? 1u : 0u) | (st.native_v1 ? 8u : 0u));
        w.put_u8(flags);
        w.put_u32(st.required_subgroup_size);
        w.put_u32(st.program_id);
        w.put_u64(st.program_hash);
        write_spec(w, st.specialisation);
    }
    write_samplers(w, s.samplers);
    write_buffer_slots(w, s.declared_buffer_slots);
    w.put_u8(static_cast<uint8_t>(s.rt_use));
    w.put_u8(s.sw_bvh_fallback);
    w.put_u8(s.has_ps_pgo_recipe ? 1u : 0u);
    if (s.has_ps_pgo_recipe) {
        write_image_class_slots(w, s.ps_pgo_recipe.image_class_slots);
        write_buffer_meta_slots(w, s.ps_pgo_recipe.buffer_meta_slots);
        write_image_meta_slots(w, s.ps_pgo_recipe.image_meta_slots);
    }
    // Keep v2 wire compatibility (0 legacy CBV-UBO and 0 legacy BUF-SSBO slots).
    w.put_u32(0u);
    w.put_u32(0u);
}

bool decode_mono_gfx_sidecar(const std::vector<uint8_t>& buf, MonoGfxSidecar& s) {
    s = {};
    SidecarReader r(buf.data(), buf.size());
    uint32_t magic = 0;
    uint8_t ver = 0;
    if (!r.get_u32(magic) || magic != kMonoGfxSidecarMagic || !r.get_u8(ver) ||
        (ver != 1u && ver != kMonoGfxSidecarVersion) || !r.get_u32(s.root_key))
        return false;
    uint32_t nin = 0;
    if (!r.get_u32(nin) || nin > 64)
        return false;
    s.vs_inputs.resize(nin);
    for (uint32_t i = 0; i < nin; ++i) {
        StageElement& e = s.vs_inputs[i];
        if (!r.get_str(e.semantic, 128) || !r.get_u32(e.semantic_index) || !r.get_u32(e.reg) || !r.get_u32(e.mask) ||
            !r.get_u8(e.component_type) || !r.get_u32(e.location))
            return false;
    }
    uint32_t nst = 0;
    if (!r.get_u32(nst) || nst == 0 || nst > 6)
        return false;
    s.stages.resize(nst);
    for (uint32_t i = 0; i < nst; ++i) {
        uint32_t st_bits = 0;
        uint8_t flags = 0;
        // Reject retired has_cbv_ubo (bit 2) / has_buf_ssbo (bit 4) and unknown bits.
        if (!r.get_u32(st_bits) || !r.get_u8(flags) || (flags & ~9u) != 0u ||
            !r.get_u32(s.stages[i].required_subgroup_size) || !r.get_u32(s.stages[i].program_id) ||
            !r.get_u64(s.stages[i].program_hash) || !read_spec(r, s.stages[i].specialisation))
            return false;
        s.stages[i].stage = static_cast<VkShaderStageFlagBits>(st_bits);
        s.stages[i].full_subgroups = (flags & 1u) != 0u;
        s.stages[i].native_v1 = (flags & 8u) != 0u;
    }
    if (!read_samplers(r, s.samplers) || !read_buffer_slots(r, s.declared_buffer_slots))
        return false;
    uint8_t rt_raw = 0, sw_bvh = 0, has_pgo = 0;
    if (!r.get_u8(rt_raw) || rt_raw > static_cast<uint8_t>(PipelineRtUse::Unknown) || !r.get_u8(sw_bvh) ||
        (sw_bvh & ~3u) != 0u || !r.get_u8(has_pgo) || has_pgo > 1u)
        return false;
    s.rt_use = static_cast<PipelineRtUse>(rt_raw);
    s.sw_bvh_fallback = sw_bvh;
    s.has_ps_pgo_recipe = has_pgo != 0u;
    if (s.has_ps_pgo_recipe) {
        if (!read_image_class_slots(r, s.ps_pgo_recipe.image_class_slots) ||
            !read_buffer_meta_slots(r, s.ps_pgo_recipe.buffer_meta_slots) ||
            !read_image_meta_slots(r, s.ps_pgo_recipe.image_meta_slots))
            return false;
    }
    if (ver >= 2u) {
        uint32_t ncbv = 0, nssbo = 0;
        if (!r.get_u32(ncbv) || ncbv != 0u || !r.get_u32(nssbo) || nssbo != 0u)
            return false;
    }
    return r.eof();
}

FsSidecar fs_sidecar_of(const ProgramTranslation& t, std::vector<RecordedLiteralSampler> samplers,
                        PgoStageRecipe recipe, PgoSpecFacts facts, PipelineRtUse rt_use, bool has_pgo_section) {
    FsSidecar s;
    s.program_id = t.program_id;
    s.specialisation = t.specialisation;
    s.samplers = std::move(samplers);
    s.declared_buffer_slots = t.declared_buffer_slots;
    s.pgo_recipe = std::move(recipe);
    s.pgo_facts = std::move(facts);
    s.rt_use = rt_use;
    s.has_pgo_section = has_pgo_section;
    s.has_input_words = true;
    s.input_words = t.input_words;
    if (t.has_stock_input_words && t.stock_input_words != t.input_words)
        s.stock_input_words = t.stock_input_words;
    s.sw_bvh_fallback = t.sw_bvh_fallback;
    s.all_addresses_from_descriptors = t.all_addresses_from_descriptors;
    s.native_abi = t.native_abi;
    return s;
}

// Upgrade a legacy pre-v5 fragment-shader sidecar (v2/v3/v4) to v5 with full descriptor-metadata recipes and persist.
bool upgrade_fs_sidecar_pgo(PipelineBinaryStore& store, const StoreKey& ckey, FsSidecar& sc, PgoStageRecipe recipe,
                            const std::vector<PipelineBinaryBlob>& blobs) {
    sc.pgo_recipe = std::move(recipe);
    sc.has_pgo_section = true;
    SidecarWriter sw;
    encode_fs_sidecar(sc, sw);
    return store.put(ckey, sw.data(), sw.size(), blobs, /*replace=*/true);
}

} // namespace host::gfx::pipeline_detail
