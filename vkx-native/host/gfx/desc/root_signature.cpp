#include "gfx/desc/root_signature.h"

#include <array>
#include <atomic>
#include <cstring>
#include <new>

#include "loader/import_registry.h"

namespace host::gfx {

namespace {

constexpr uint32_t kFourccDXBC = 0x43425844u; // "DXBC"
constexpr uint32_t kFourccRTS0 = 0x30535452u; // "RTS0"
constexpr uint32_t kFourccPRIV = 0x56495250u; // "PRIV"

constexpr char kNameDescBlob[] = "ID3DBlob";
constexpr char kNameRsDeser[] = "ID3D12RootSignatureDeserializer";
constexpr char kNameRsVerDeser[] = "ID3D12VersionedRootSignatureDeserializer";

template <typename T> bool read_pod(const uint8_t* base, size_t size, size_t offset, T& out) noexcept {
    if (offset > size || sizeof(T) > size - offset)
        return false;
    std::memcpy(&out, base + offset, sizeof(T));
    return true;
}

void append_bytes(std::vector<uint8_t>& dst, const void* src, size_t n) {
    const auto* b = static_cast<const uint8_t*>(src);
    dst.insert(dst.end(), b, b + n);
}

void append_u32(std::vector<uint8_t>& dst, uint32_t v) {
    append_bytes(dst, &v, sizeof(v));
}

// Q38 _lod (0x1455ac74a / 0x1455ac76d / 0x1455ac78e):
// 0xFF + raw f32, or single byte b -> b * 0.125f - 3.0f (exact in IEEE-754 f32).
float decode_priv_lod(const uint8_t* b, size_t& pos) noexcept {
    if (b[pos] == 0xFFu) {
        float f = 0.0f;
        std::memcpy(&f, b + pos + 1, sizeof(float));
        pos += 5;
        return f;
    }
    const float f = static_cast<float>(b[pos]) * 0.125f - 3.0f;
    pos += 1;
    return f;
}

bool can_encode_console_key(const RootLayout& layout) noexcept {
    if ((layout.flags & 0xFFFF0000u) != 0)
        return false;
    for (const auto& p : layout.parameters) {
        if (p.parameter_type == 2u) // Root CBV cannot be encoded in PRIV
            return false;
    }
    return true;
}

// Encodes an empty/local signature (e.g. 0x14247fc40 flags=0x80) into an 8-byte Q38 PRIV dc e2 part.
bool try_encode_empty_priv_part(const RootLayout& layout, std::vector<uint8_t>& out_priv) {
    if (!layout.parameters.empty() || !layout.static_samplers.empty() || (layout.flags & 0xFFFF0000u) != 0)
        return false;
    const uint16_t flags16 = static_cast<uint16_t>(layout.flags & 0xFFFFu);
    const uint16_t id16 = compute_console_layout_id(layout);
    out_priv.clear();
    out_priv.reserve(8);
    out_priv.push_back(0xDCu);
    out_priv.push_back(0xE2u);
    out_priv.push_back(0u); // nparams
    out_priv.push_back(static_cast<uint8_t>(flags16 & 0xFFu));
    out_priv.push_back(static_cast<uint8_t>((flags16 >> 8) & 0xFFu));
    out_priv.push_back(static_cast<uint8_t>(id16 & 0xFFu));
    out_priv.push_back(static_cast<uint8_t>((id16 >> 8) & 0xFFu));
    out_priv.push_back(0u); // nsamp
    return true;
}

bool decode_rts0_payload(const uint8_t* base, size_t size, RootLayout& out) {
    uint32_t version = 0;
    uint32_t num_params = 0;
    uint32_t params_off = 0;
    uint32_t num_samplers = 0;
    uint32_t samplers_off = 0;
    uint32_t flags = 0;

    if (!read_pod(base, size, 0x00, version) || !read_pod(base, size, 0x04, num_params) ||
        !read_pod(base, size, 0x08, params_off) || !read_pod(base, size, 0x0c, num_samplers) ||
        !read_pod(base, size, 0x10, samplers_off) || !read_pod(base, size, 0x14, flags)) {
        return false;
    }
    if (version != 1u && version != 2u)
        return false;
    if (num_params > 256u || num_samplers > 256u)
        return false;

    out = RootLayout{};
    out.version = version;
    out.flags = flags;
    out.parameters.reserve(num_params);
    out.static_samplers.reserve(num_samplers);
    out.from_priv = false;
    out.priv_end_check_ok = true;

    for (uint32_t i = 0; i < num_params; ++i) {
        const size_t entry_off = static_cast<size_t>(params_off) + static_cast<size_t>(i) * 12u;
        uint32_t ptype = 0;
        uint32_t vis = 0;
        uint32_t data_off = 0;
        if (!read_pod(base, size, entry_off + 0, ptype) || !read_pod(base, size, entry_off + 4, vis) ||
            !read_pod(base, size, entry_off + 8, data_off)) {
            return false;
        }

        RootParameterLayout p{};
        p.parameter_type = ptype;
        p.shader_visibility = vis;

        if (ptype == 0u) { // DESCRIPTOR_TABLE
            uint32_t num_ranges = 0;
            uint32_t ranges_off = 0;
            if (!read_pod(base, size, data_off + 0, num_ranges) || !read_pod(base, size, data_off + 4, ranges_off))
                return false;
            if (num_ranges > 4096u)
                return false;
            p.declared_ranges = num_ranges;
            p.ranges.reserve(num_ranges);
            const size_t stride = (version == 1u) ? sizeof(D3D12DescriptorRange) : sizeof(D3D12DescriptorRange1);
            for (uint32_t r = 0; r < num_ranges; ++r) {
                const size_t roff = static_cast<size_t>(ranges_off) + static_cast<size_t>(r) * stride;
                RootDescriptorRangeLayout rl{};
                if (version == 1u) {
                    D3D12DescriptorRange dr{};
                    if (!read_pod(base, size, roff, dr))
                        return false;
                    rl.range_type = dr.range_type;
                    rl.num_descriptors = dr.num_descriptors;
                    rl.base_shader_register = dr.base_shader_register;
                    rl.register_space = dr.register_space;
                    rl.flags = 0;
                    rl.offset_in_descriptors_from_table_start = dr.offset_in_descriptors_from_table_start;
                } else {
                    D3D12DescriptorRange1 dr1{};
                    if (!read_pod(base, size, roff, dr1))
                        return false;
                    rl.range_type = dr1.range_type;
                    rl.num_descriptors = dr1.num_descriptors;
                    rl.base_shader_register = dr1.base_shader_register;
                    rl.register_space = dr1.register_space;
                    rl.flags = dr1.flags;
                    rl.offset_in_descriptors_from_table_start = dr1.offset_in_descriptors_from_table_start;
                }
                p.ranges.push_back(rl);
            }
        } else if (ptype == 1u) { // 32BIT_CONSTANTS
            if (!read_pod(base, size, data_off, p.constants))
                return false;
        } else if (ptype == 2u || ptype == 3u || ptype == 4u) { // CBV / SRV / UAV
            if (version == 1u) {
                D3D12RootDescriptor rd{};
                if (!read_pod(base, size, data_off, rd))
                    return false;
                p.descriptor.shader_register = rd.shader_register;
                p.descriptor.register_space = rd.register_space;
                p.descriptor.flags = 0;
            } else {
                if (!read_pod(base, size, data_off, p.descriptor))
                    return false;
            }
        } else {
            return false;
        }

        out.parameters.push_back(std::move(p));
    }

    for (uint32_t i = 0; i < num_samplers; ++i) {
        const size_t soff = static_cast<size_t>(samplers_off) + static_cast<size_t>(i) * sizeof(D3D12StaticSamplerDesc);
        D3D12StaticSamplerDesc s{};
        if (!read_pod(base, size, soff, s))
            return false;
        out.static_samplers.push_back(s);
    }

    if (can_encode_console_key(out)) {
        out.layout_id = compute_console_layout_id(out);
        out.console_cache_key = (out.flags & 0xFFFFu) | (static_cast<uint32_t>(out.layout_id) << 16);
        out.has_console_cache_key = true;
    }

    return true;
}

// ---------------------------------------------------------------- ID3DBlob (slots 1, 2, 3, 4; all others stop loudly)
struct DescBlob {
    void* const* vtable = nullptr;
    std::atomic<uint32_t> ref_count{1};
    std::vector<uint8_t> bytes;
};

GFX_MS_ABI uint32_t desc_blob_add_ref(DescBlob* self) {
    return self->ref_count.fetch_add(1) + 1;
}
GFX_MS_ABI uint32_t desc_blob_release(DescBlob* self) {
    uint32_t r = self->ref_count.fetch_sub(1) - 1;
    if (r == 0)
        delete self;
    return r;
}
GFX_MS_ABI void* desc_blob_get_ptr(DescBlob* self) {
    return self->bytes.data();
}
GFX_MS_ABI uint64_t desc_blob_get_size(DescBlob* self) {
    return self->bytes.size();
}

const std::array<void*, 8>& desc_blob_vtable() {
    static const auto vt = [] {
        auto t = make_unimplemented_vtable<kNameDescBlob, 8>();
        t[1] = reinterpret_cast<void*>(&desc_blob_add_ref);
        t[2] = reinterpret_cast<void*>(&desc_blob_release);
        t[3] = reinterpret_cast<void*>(&desc_blob_get_ptr);
        t[4] = reinterpret_cast<void*>(&desc_blob_get_size);
        return t;
    }();
    return vt;
}

// ---------------------------------------------------------------- ID3D12[Versioned]RootSignatureDeserializer
struct XsRootSignatureDeserializer {
    void* const* vtable = nullptr;
    std::atomic<uint32_t> ref_count{1};
    bool is_versioned = false;

    RootLayout layout;

    // Stable in-memory v1.0 view (20-byte D3D12DescriptorRange entries, verified at
    // amd_fidelityfx_upscaler_xbox+0x4fa7)
    std::vector<D3D12DescriptorRange> ranges_1_0;
    std::vector<D3D12RootParameter> params_1_0;
    D3D12VersionedRootSignatureDesc versioned_1_0{};

    // Stable in-memory v1.1 view (24-byte D3D12DescriptorRange1 entries)
    std::vector<D3D12DescriptorRange1> ranges_1_1;
    std::vector<D3D12RootParameter1> params_1_1;
    D3D12VersionedRootSignatureDesc versioned_1_1{};

    void materialize_views() {
        size_t total_ranges = 0;
        for (const auto& p : layout.parameters) {
            if (p.parameter_type == 0u)
                total_ranges += p.ranges.size();
        }
        ranges_1_0.clear();
        ranges_1_0.reserve(total_ranges);
        ranges_1_1.clear();
        ranges_1_1.reserve(total_ranges);

        params_1_0.clear();
        params_1_0.reserve(layout.parameters.size());
        params_1_1.clear();
        params_1_1.reserve(layout.parameters.size());

        for (const auto& p : layout.parameters) {
            D3D12RootParameter p0{};
            p0.parameter_type = p.parameter_type;
            p0.shader_visibility = p.shader_visibility;

            D3D12RootParameter1 p1{};
            p1.parameter_type = p.parameter_type;
            p1.shader_visibility = p.shader_visibility;

            if (p.parameter_type == 0u) {
                const size_t base0 = ranges_1_0.size();
                const size_t base1 = ranges_1_1.size();
                for (const auto& r : p.ranges) {
                    ranges_1_0.push_back({r.range_type, r.num_descriptors, r.base_shader_register, r.register_space,
                                          r.offset_in_descriptors_from_table_start});
                    ranges_1_1.push_back({r.range_type, r.num_descriptors, r.base_shader_register, r.register_space,
                                          r.flags, r.offset_in_descriptors_from_table_start});
                }
                p0.descriptor_table.num_descriptor_ranges = static_cast<uint32_t>(p.ranges.size());
                p0.descriptor_table.descriptor_ranges = p.ranges.empty() ? nullptr : &ranges_1_0[base0];
                p1.descriptor_table.num_descriptor_ranges = static_cast<uint32_t>(p.ranges.size());
                p1.descriptor_table.descriptor_ranges = p.ranges.empty() ? nullptr : &ranges_1_1[base1];
            } else if (p.parameter_type == 1u) {
                p0.constants = p.constants;
                p1.constants = p.constants;
            } else {
                p0.descriptor.shader_register = p.descriptor.shader_register;
                p0.descriptor.register_space = p.descriptor.register_space;
                p1.descriptor = p.descriptor;
            }

            params_1_0.push_back(p0);
            params_1_1.push_back(p1);
        }

        versioned_1_0 = {};
        versioned_1_0.version = 1u;
        versioned_1_0.desc_1_0.num_parameters = static_cast<uint32_t>(params_1_0.size());
        versioned_1_0.desc_1_0.parameters = params_1_0.empty() ? nullptr : params_1_0.data();
        versioned_1_0.desc_1_0.num_static_samplers = static_cast<uint32_t>(layout.static_samplers.size());
        versioned_1_0.desc_1_0.static_samplers =
            layout.static_samplers.empty() ? nullptr : layout.static_samplers.data();
        versioned_1_0.desc_1_0.flags = layout.flags;

        versioned_1_1 = {};
        versioned_1_1.version = 2u;
        versioned_1_1.desc_1_1.num_parameters = static_cast<uint32_t>(params_1_1.size());
        versioned_1_1.desc_1_1.parameters = params_1_1.empty() ? nullptr : params_1_1.data();
        versioned_1_1.desc_1_1.num_static_samplers = static_cast<uint32_t>(layout.static_samplers.size());
        versioned_1_1.desc_1_1.static_samplers =
            layout.static_samplers.empty() ? nullptr : layout.static_samplers.data();
        versioned_1_1.desc_1_1.flags = layout.flags;
    }
};

GFX_MS_ABI int32_t rs_deser_qi(XsRootSignatureDeserializer* self, const Guid* riid, void** pp_out) {
    if (!riid || !pp_out)
        return kE_POINTER;
    if (*riid == kIID_IUnknown || (!self->is_versioned && *riid == kIID_ID3D12RootSignatureDeserializer) ||
        (self->is_versioned && *riid == kIID_ID3D12VersionedRootSignatureDeserializer)) {
        self->ref_count.fetch_add(1);
        *pp_out = self;
        return kS_OK;
    }
    *pp_out = nullptr;
    return kE_NOINTERFACE;
}

GFX_MS_ABI uint32_t rs_deser_add_ref(XsRootSignatureDeserializer* self) {
    return self->ref_count.fetch_add(1) + 1;
}

GFX_MS_ABI uint32_t rs_deser_release(XsRootSignatureDeserializer* self) {
    uint32_t r = self->ref_count.fetch_sub(1) - 1;
    if (r == 0)
        delete self;
    return r;
}

GFX_MS_ABI const D3D12RootSignatureDesc* rs_deser_get_desc_1_0(XsRootSignatureDeserializer* self) {
    return &self->versioned_1_0.desc_1_0;
}

GFX_MS_ABI int32_t rs_ver_deser_get_desc_at_version(XsRootSignatureDeserializer* self, uint32_t convert_to_version,
                                                    const D3D12VersionedRootSignatureDesc** pp_desc) {
    if (!pp_desc)
        return kE_POINTER;
    if (convert_to_version == 1u) {
        *pp_desc = &self->versioned_1_0;
        return kS_OK;
    }
    if (convert_to_version == 2u) {
        *pp_desc = &self->versioned_1_1;
        return kS_OK;
    }
    *pp_desc = nullptr;
    return kE_INVALIDARG;
}

GFX_MS_ABI const D3D12VersionedRootSignatureDesc* rs_ver_deser_get_unconverted(XsRootSignatureDeserializer* self) {
    return (self->layout.version == 1u) ? &self->versioned_1_0 : &self->versioned_1_1;
}

const std::array<void*, 8>& rs_deser_vtable() {
    static const auto vt = [] {
        auto t = make_unimplemented_vtable<kNameRsDeser, 8>();
        t[0] = reinterpret_cast<void*>(&rs_deser_qi);
        t[1] = reinterpret_cast<void*>(&rs_deser_add_ref);
        t[2] = reinterpret_cast<void*>(&rs_deser_release);
        t[3] = reinterpret_cast<void*>(&rs_deser_get_desc_1_0);
        return t;
    }();
    return vt;
}

const std::array<void*, 8>& rs_ver_deser_vtable() {
    static const auto vt = [] {
        auto t = make_unimplemented_vtable<kNameRsVerDeser, 8>();
        t[0] = reinterpret_cast<void*>(&rs_deser_qi);
        t[1] = reinterpret_cast<void*>(&rs_deser_add_ref);
        t[2] = reinterpret_cast<void*>(&rs_deser_release);
        t[3] = reinterpret_cast<void*>(&rs_ver_deser_get_desc_at_version);
        t[4] = reinterpret_cast<void*>(&rs_ver_deser_get_unconverted);
        return t;
    }();
    return vt;
}

} // namespace

uint16_t compute_console_layout_id(const RootLayout& layout) noexcept {
    uint32_t tables = 0;
    uint32_t dwords = 0;
    uint32_t srvs = 0;
    for (const auto& p : layout.parameters) {
        if (p.parameter_type == 0u)
            ++tables;
        else if (p.parameter_type == 1u)
            dwords += p.constants.num_32bit_values;
        else if (p.parameter_type == 3u)
            ++srvs;
    }
    return static_cast<uint16_t>((tables & 0x7u) | ((dwords & 0x1Fu) << 3) | ((srvs & 0xFFu) << 8));
}

bool decode_priv_packed_root_signature(const uint8_t* packed, size_t len, RootLayout& out) {
    out = RootLayout{};
    out.version = 2u;
    out.from_priv = true;
    if (!packed) {
        out.priv_end_check_ok = false;
        return false;
    }

    // Pad with 64 zero bytes so malformed/overrunning synthetic inputs match the game's
    // zero-padded oracle buffer (root_signature.py line 88) without reading out of bounds.
    std::vector<uint8_t> buf(len + 64u, 0u);
    if (len > 0)
        std::memcpy(buf.data(), packed, len);
    const uint8_t* b = buf.data();

    const uint32_t nparams = b[0];
    const uint32_t flags = static_cast<uint32_t>(b[1]) | (static_cast<uint32_t>(b[2]) << 8);
    const uint16_t ident = static_cast<uint16_t>(static_cast<uint32_t>(b[3]) | (static_cast<uint32_t>(b[4]) << 8));
    const uint32_t nsamp = b[5];

    out.flags = flags;
    out.layout_id = ident;
    out.console_cache_key = flags | (static_cast<uint32_t>(ident) << 16);
    out.has_console_cache_key = true;
    out.parameters.reserve(nparams);
    out.static_samplers.reserve(nsamp);

    auto ensure_room = [&](size_t need) {
        if (need > buf.size())
            buf.resize(need + 64u, 0u);
        b = buf.data();
    };

    size_t p = 6;
    for (uint32_t i = 0; i < nparams; ++i) {
        ensure_room(p + 2);
        const uint32_t b0 = b[p];
        const uint32_t b1 = b[p + 1];
        const uint32_t kind = b0 & 3u;

        RootParameterLayout param{};
        param.shader_visibility = 0u; // ALL (0x1455ac6bb)

        if (kind == 0u) { // TABLE (0x1455ac86d)
            param.parameter_type = 0u;
            const uint32_t space = (b0 >> 2) & 3u;
            const uint32_t declared = (b1 << 4) | (b0 >> 4);
            param.declared_ranges = declared;
            p += 2;
            param.ranges.reserve(declared);

            for (uint32_t rtype = 0; rtype < 4u; ++rtype) {
                ensure_room(p + 2);
                const uint32_t g = b[p];
                if (g == 0u) {
                    p += 1;
                    continue;
                }
                const uint32_t count = (static_cast<uint32_t>(b[p + 1]) << 4) | (g >> 4);
                const uint32_t width = (g & 0xFu) + 3u; // 3..18 bits
                p += 2;

                // MSB-first whole-byte accumulator (0x1455ac920-0x1455ac976); drops leftover bits at group end.
                uint32_t acc = 0;
                uint32_t have = 0;
                for (uint32_t j = 0; j < count; ++j) {
                    while (have < width) {
                        ensure_room(p + 1);
                        acc |= static_cast<uint32_t>(b[p++]) << (24u - have);
                        have += 8u;
                    }
                    const uint32_t reg = acc >> (32u - width);
                    acc <<= width;
                    have -= width;

                    RootDescriptorRangeLayout rl{};
                    rl.range_type = rtype;
                    rl.num_descriptors = 1u;
                    rl.base_shader_register = reg;
                    rl.register_space = space;
                    rl.flags = 1u; // D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                    rl.offset_in_descriptors_from_table_start = 0xFFFFFFFFu;
                    param.ranges.push_back(rl);
                }
            }
        } else if (kind == 1u) { // 32BIT_CONSTANTS (0x1455acbb3)
            param.parameter_type = 1u;
            param.constants.shader_register = (b1 << 1) | (b0 >> 7);
            param.constants.register_space = 0u;
            param.constants.num_32bit_values = (b0 >> 2) & 0x1Fu;
            p += 2;
        } else { // kind 2 = ROOT SRV (3), kind 3 = ROOT UAV (4) (0x1455acbdc / 0x1455acc55)
            param.parameter_type = (kind == 2u) ? 3u : 4u;
            param.descriptor.shader_register = (b1 << 2) | (b0 >> 6);
            param.descriptor.register_space = (b0 >> 4) & 3u;
            param.descriptor.flags = 0u;
            p += 2;
        }
        out.parameters.push_back(std::move(param));
    }

    for (uint32_t i = 0; i < nsamp; ++i) {
        ensure_room(p + 21u);
        D3D12StaticSamplerDesc s{};
        s.filter = static_cast<uint32_t>(b[p]) | (static_cast<uint32_t>(b[p + 1]) << 8);
        s.address_u = b[p + 2] & 0xFu;
        s.address_v = b[p + 2] >> 4;
        s.address_w = b[p + 3] & 0xFu;
        s.comparison_func = b[p + 3] >> 4;
        s.max_anisotropy = b[p + 4] & 0x1Fu;
        s.border_color = b[p + 4] >> 5;
        p += 5;

        s.mip_lod_bias = decode_priv_lod(b, p);
        s.min_lod = decode_priv_lod(b, p);
        s.max_lod = decode_priv_lod(b, p);

        s.shader_register = b[p] & 0x3Fu;
        s.register_space = b[p] >> 6;
        s.shader_visibility = 0u; // ALL (0x1455ac7c8)
        p += 1;
        out.static_samplers.push_back(s);
    }

    out.priv_consumed = p;
    out.priv_end_check_ok = (p <= len) && ((len - p) <= 3u);
    return out.priv_end_check_ok;
}

bool decode_priv_part_root_signature(const uint8_t* priv_data, size_t priv_len, RootLayout& out) {
    if (!priv_data || priv_len < 2u || priv_data[0] != 0xDCu || priv_data[1] != 0xE2u) {
        out = RootLayout{};
        out.from_priv = true;
        out.priv_end_check_ok = false;
        return false;
    }
    return decode_priv_packed_root_signature(priv_data + 2, priv_len - 2, out);
}

bool serialize_root_layout_dxbc(const RootLayout& layout, std::vector<uint8_t>& out_dxbc) {
    std::vector<D3D12RootParameter1> params(layout.parameters.size());
    std::vector<std::vector<D3D12DescriptorRange1>> ranges(layout.parameters.size());
    for (size_t i = 0; i < params.size(); ++i) {
        const RootParameterLayout& p = layout.parameters[i];
        D3D12RootParameter1& q = params[i];
        q = D3D12RootParameter1{};
        q.parameter_type = p.parameter_type;
        q.shader_visibility = p.shader_visibility;
        if (p.parameter_type == 0) {
            for (const RootDescriptorRangeLayout& r : p.ranges)
                ranges[i].push_back({r.range_type, r.num_descriptors, r.base_shader_register, r.register_space, r.flags,
                                     r.offset_in_descriptors_from_table_start});
            q.descriptor_table = {uint32_t(ranges[i].size()), ranges[i].data()};
        } else if (p.parameter_type == 1) {
            q.constants = p.constants;
        } else {
            q.descriptor = p.descriptor;
        }
    }
    D3D12VersionedRootSignatureDesc d{};
    d.version = 2;
    d.desc_1_1 = {uint32_t(params.size()), params.data(), uint32_t(layout.static_samplers.size()),
                  layout.static_samplers.data(), layout.flags};
    return serialize_versioned_root_signature_dxbc(d, out_dxbc);
}

bool serialize_versioned_root_signature_dxbc(const D3D12VersionedRootSignatureDesc& desc,
                                             std::vector<uint8_t>& out_dxbc) {
    if (desc.version != 1u && desc.version != 2u)
        return false;

    const bool is_v1 = (desc.version == 1u);
    const uint32_t num_params = is_v1 ? desc.desc_1_0.num_parameters : desc.desc_1_1.num_parameters;
    const uint32_t num_samplers = is_v1 ? desc.desc_1_0.num_static_samplers : desc.desc_1_1.num_static_samplers;
    const uint32_t flags = is_v1 ? desc.desc_1_0.flags : desc.desc_1_1.flags;
    const D3D12StaticSamplerDesc* samplers = is_v1 ? desc.desc_1_0.static_samplers : desc.desc_1_1.static_samplers;

    if (num_params > 0 && (is_v1 ? (desc.desc_1_0.parameters == nullptr) : (desc.desc_1_1.parameters == nullptr)))
        return false;
    if (num_samplers > 0 && samplers == nullptr)
        return false;

    std::vector<uint8_t> rts0;
    rts0.reserve(24u + num_params * 32u + num_samplers * sizeof(D3D12StaticSamplerDesc));

    const uint32_t params_off = 0x18u;
    append_u32(rts0, desc.version);
    append_u32(rts0, num_params);
    append_u32(rts0, params_off);
    append_u32(rts0, num_samplers);
    append_u32(rts0, 0u); // samplers_off patched below
    append_u32(rts0, flags);

    const size_t dir_start = rts0.size();
    rts0.resize(dir_start + static_cast<size_t>(num_params) * 12u, 0u);

    for (uint32_t i = 0; i < num_params; ++i) {
        const uint32_t ptype =
            is_v1 ? desc.desc_1_0.parameters[i].parameter_type : desc.desc_1_1.parameters[i].parameter_type;
        const uint32_t vis =
            is_v1 ? desc.desc_1_0.parameters[i].shader_visibility : desc.desc_1_1.parameters[i].shader_visibility;
        const uint32_t data_off = static_cast<uint32_t>(rts0.size());

        std::memcpy(rts0.data() + dir_start + i * 12u + 0, &ptype, 4);
        std::memcpy(rts0.data() + dir_start + i * 12u + 4, &vis, 4);
        std::memcpy(rts0.data() + dir_start + i * 12u + 8, &data_off, 4);

        if (ptype == 0u) {
            const uint32_t nr = is_v1 ? desc.desc_1_0.parameters[i].descriptor_table.num_descriptor_ranges
                                      : desc.desc_1_1.parameters[i].descriptor_table.num_descriptor_ranges;
            const uint32_t ranges_off = static_cast<uint32_t>(rts0.size()) + 8u;
            append_u32(rts0, nr);
            append_u32(rts0, ranges_off);
            if (is_v1) {
                const auto* rptr = desc.desc_1_0.parameters[i].descriptor_table.descriptor_ranges;
                if (nr > 0 && !rptr)
                    return false;
                if (nr > 0)
                    append_bytes(rts0, rptr, static_cast<size_t>(nr) * sizeof(D3D12DescriptorRange));
            } else {
                const auto* rptr = desc.desc_1_1.parameters[i].descriptor_table.descriptor_ranges;
                if (nr > 0 && !rptr)
                    return false;
                if (nr > 0)
                    append_bytes(rts0, rptr, static_cast<size_t>(nr) * sizeof(D3D12DescriptorRange1));
            }
        } else if (ptype == 1u) {
            const auto& c = is_v1 ? desc.desc_1_0.parameters[i].constants : desc.desc_1_1.parameters[i].constants;
            append_bytes(rts0, &c, sizeof(D3D12RootConstants));
        } else if (ptype == 2u || ptype == 3u || ptype == 4u) {
            if (is_v1) {
                const auto& d = desc.desc_1_0.parameters[i].descriptor;
                append_bytes(rts0, &d, sizeof(D3D12RootDescriptor));
            } else {
                const auto& d = desc.desc_1_1.parameters[i].descriptor;
                append_bytes(rts0, &d, sizeof(D3D12RootDescriptor1));
            }
        } else {
            return false;
        }
    }

    const uint32_t samplers_off = static_cast<uint32_t>(rts0.size());
    std::memcpy(rts0.data() + 0x10u, &samplers_off, 4);
    if (num_samplers > 0)
        append_bytes(rts0, samplers, static_cast<size_t>(num_samplers) * sizeof(D3D12StaticSamplerDesc));

    RootLayout tmp_layout{};
    tmp_layout.flags = flags;
    std::vector<uint8_t> priv;
    const bool has_priv = (num_params == 0 && num_samplers == 0) && try_encode_empty_priv_part(tmp_layout, priv);

    const uint32_t chunk_count = has_priv ? 2u : 1u;
    const uint32_t rts0_off = 32u + chunk_count * 4u;
    const uint32_t priv_off = rts0_off + 8u + static_cast<uint32_t>(rts0.size());
    const uint32_t total_size = has_priv ? (priv_off + 8u + static_cast<uint32_t>(priv.size()))
                                         : (rts0_off + 8u + static_cast<uint32_t>(rts0.size()));

    out_dxbc.clear();
    out_dxbc.reserve(total_size);

    append_u32(out_dxbc, kFourccDXBC);
    uint8_t zero_hash[16]{};
    append_bytes(out_dxbc, zero_hash, sizeof(zero_hash));
    append_u32(out_dxbc, 1u);
    append_u32(out_dxbc, total_size);
    append_u32(out_dxbc, chunk_count);
    append_u32(out_dxbc, rts0_off);
    if (has_priv)
        append_u32(out_dxbc, priv_off);

    append_u32(out_dxbc, kFourccRTS0);
    append_u32(out_dxbc, static_cast<uint32_t>(rts0.size()));
    append_bytes(out_dxbc, rts0.data(), rts0.size());

    if (has_priv) {
        append_u32(out_dxbc, kFourccPRIV);
        append_u32(out_dxbc, static_cast<uint32_t>(priv.size()));
        append_bytes(out_dxbc, priv.data(), priv.size());
    }

    return true;
}

TableUavSlots table_uav_slots(const RootLayout& layout) {
    TableUavSlots out;
    out.known = true;
    for (size_t p = 0; p < layout.parameters.size(); ++p) {
        const RootParameterLayout& param = layout.parameters[p];
        if (param.parameter_type != 0)
            continue;
        uint32_t next = 0;
        for (const RootDescriptorRangeLayout& r : param.ranges) {
            const uint32_t first = r.offset_in_descriptors_from_table_start == 0xFFFFFFFFu
                                       ? next
                                       : r.offset_in_descriptors_from_table_start;
            next = first + r.num_descriptors;
            if (r.range_type != 1 || r.num_descriptors == 0)
                continue;
            if (out.runs && out.run[out.runs - 1].parameter == p &&
                uint32_t(out.run[out.runs - 1].first) + out.run[out.runs - 1].count == first) {
                out.run[out.runs - 1].count = uint16_t(out.run[out.runs - 1].count + r.num_descriptors);
            } else if (out.runs == TableUavSlots::kMaxRuns || p > 0xff || next > 0xffff) {
                out.overflow = true;
            } else {
                out.run[out.runs++] = {uint8_t(p), uint16_t(first), uint16_t(r.num_descriptors)};
            }
        }
    }
    return out;
}

uint32_t table_slots(const RootParameterLayout& param) noexcept {
    if (param.parameter_type != 0)
        return UINT32_MAX;
    uint32_t next = 0, end = 0;
    for (const RootDescriptorRangeLayout& r : param.ranges) {
        if (r.num_descriptors == 0xFFFFFFFFu)
            return UINT32_MAX;
        const uint32_t first =
            r.offset_in_descriptors_from_table_start == 0xFFFFFFFFu ? next : r.offset_in_descriptors_from_table_start;
        next = first + r.num_descriptors;
        end = std::max(end, next);
    }
    return end;
}

bool decode_root_signature_blob(const void* data, size_t size, RootLayout& out) {
    if (!data || size < 8u)
        return false;
    const auto* base = static_cast<const uint8_t*>(data);

    uint32_t magic = 0;
    if (!read_pod(base, size, 0, magic))
        return false;

    if (magic == kFourccDXBC) {
        uint32_t total_size = 0;
        uint32_t chunk_count = 0;
        if (!read_pod(base, size, 0x18, total_size) || !read_pod(base, size, 0x1c, chunk_count))
            return false;
        if (chunk_count == 0 || chunk_count > 64u)
            return false;

        const uint8_t* rts0_ptr = nullptr;
        uint32_t rts0_size = 0;
        const uint8_t* priv_ptr = nullptr;
        uint32_t priv_size = 0;

        for (uint32_t i = 0; i < chunk_count; ++i) {
            uint32_t coff = 0;
            if (!read_pod(base, size, 0x20 + static_cast<size_t>(i) * 4u, coff))
                return false;
            uint32_t fourcc = 0;
            uint32_t csize = 0;
            if (!read_pod(base, size, coff + 0, fourcc) || !read_pod(base, size, coff + 4, csize))
                return false;
            if (static_cast<size_t>(coff) + 8u + csize > size)
                return false;
            if (fourcc == kFourccRTS0) {
                rts0_ptr = base + coff + 8u;
                rts0_size = csize;
            } else if (fourcc == kFourccPRIV) {
                priv_ptr = base + coff + 8u;
                priv_size = csize;
            }
        }

        if (rts0_ptr)
            return decode_rts0_payload(rts0_ptr, rts0_size, out);
        if (priv_ptr)
            return decode_priv_part_root_signature(priv_ptr, priv_size, out);
        return false;
    }

    if (base[0] == 0xDCu && base[1] == 0xE2u)
        return decode_priv_part_root_signature(base, size, out);

    return decode_rts0_payload(base, size, out);
}

int32_t create_root_signature_deserializer(const void* src_data, uint64_t src_size, const Guid* riid,
                                           void** pp_deserializer) {
    if (!pp_deserializer || !riid)
        return kE_POINTER;
    *pp_deserializer = nullptr;
    if (!src_data || src_size == 0)
        return kE_INVALIDARG;

    bool want_versioned = false;
    if (*riid == kIID_ID3D12RootSignatureDeserializer) {
        want_versioned = false;
    } else if (*riid == kIID_ID3D12VersionedRootSignatureDeserializer) {
        want_versioned = true;
    } else {
        return kE_NOINTERFACE;
    }

    RootLayout layout;
    if (!decode_root_signature_blob(src_data, static_cast<size_t>(src_size), layout))
        return kE_INVALIDARG;

    auto* obj = new (std::nothrow) XsRootSignatureDeserializer();
    if (!obj)
        return kE_OUTOFMEMORY;
    obj->is_versioned = want_versioned;
    obj->vtable = want_versioned ? rs_ver_deser_vtable().data() : rs_deser_vtable().data();
    obj->layout = std::move(layout);
    obj->materialize_views();

    *pp_deserializer = obj;
    return kS_OK;
}

extern "C" {

GFX_MS_ABI int32_t host_D3D12SerializeVersionedRootSignature(const D3D12VersionedRootSignatureDesc* desc,
                                                             void** pp_blob, void** pp_error_blob) {
    if (pp_error_blob)
        *pp_error_blob = nullptr;
    if (!desc || !pp_blob)
        return kE_POINTER;
    *pp_blob = nullptr;

    std::vector<uint8_t> bytes;
    if (!serialize_versioned_root_signature_dxbc(*desc, bytes))
        return kE_INVALIDARG;

    auto* blob = new (std::nothrow) DescBlob();
    if (!blob)
        return kE_OUTOFMEMORY;
    blob->vtable = desc_blob_vtable().data();
    blob->bytes = std::move(bytes);
    *pp_blob = blob;
    return kS_OK;
}

GFX_MS_ABI int32_t host_D3D12CreateRootSignatureDeserializer(const void* src_data, uint64_t src_size, const Guid* riid,
                                                             void** pp_deserializer) {
    return create_root_signature_deserializer(src_data, src_size, riid, pp_deserializer);
}

} // extern "C"

void register_desc_imports(ImportRegistry& registry) {
    registry.bind("d3d12_xs.dll", "D3D12SerializeVersionedRootSignature",
                  reinterpret_cast<void*>(&host_D3D12SerializeVersionedRootSignature));
    registry.bind("d3d12_xs.dll", "D3D12CreateRootSignatureDeserializer",
                  reinterpret_cast<void*>(&host_D3D12CreateRootSignatureDeserializer));
}

} // namespace host::gfx
