#include "diag/diag.h"
#include "gfx/d3d12_pipelines_internal.h"
#include "gfx/fssm_used_resources.h"
#include "gfx/texture_lod_bias.h"
#include "loader/import_registry.h"
#include "os/file.h"

#include <algorithm>
#include <cinttypes>
#include <filesystem>

namespace host::gfx {

namespace pipeline_detail {

// SS-09: Decode the root signature the translator actually translates (DXBC PRIV chunk when present, else RTS0 /
// raw PRIV / raw RTS0) so own_root_layout and uav_slots match the translated shader's exact table extents.
bool decode_translated_root_signature_blob(const void* data, size_t size, RootLayout& out) {
    if (!data || size < 8u)
        return false;
    const auto* base = static_cast<const uint8_t*>(data);
    uint32_t magic = 0;
    std::memcpy(&magic, base, 4);
    if (magic == 0x43425844u /*DXBC*/ && size >= 0x20u) {
        uint32_t chunk_count = 0;
        std::memcpy(&chunk_count, base + 0x1c, 4);
        if (chunk_count > 0 && chunk_count <= 64u && 0x20u + size_t(chunk_count) * 4u <= size) {
            bool saw_priv = false;
            for (uint32_t i = 0; i < chunk_count; ++i) {
                uint32_t coff = 0;
                std::memcpy(&coff, base + 0x20 + size_t(i) * 4u, 4);
                if (size_t(coff) + 8u > size)
                    continue;
                uint32_t fourcc = 0, csize = 0;
                std::memcpy(&fourcc, base + coff, 4);
                std::memcpy(&csize, base + coff + 4, 4);
                if (fourcc == 0x56495250u /*PRIV*/) {
                    saw_priv = true;
                    if (size_t(coff) + 8u + csize <= size &&
                        decode_priv_part_root_signature(base + coff + 8u, csize, out))
                        return true;
                }
            }
            // S11: When a PRIV chunk is present but fails host decoding, do NOT fall back to a potentially narrower
            // RTS0 chunk — return false so callers fall back conservatively to the bound/program layout union.
            if (saw_priv)
                return false;
        }
    }
    return decode_root_signature_blob(data, size, out);
}

TableUavSlots filter_stage_table_uav_slots(const RootLayout& own, const void* dxbc, size_t dxbc_size,
                                           uint32_t payload_index, bool& out_unbounded, bool* out_table_unbounded) {
    bool root_unbounded = false;
    const TableUavSlots root_uavs = bounded_table_uav_slots(own, root_unbounded);
    auto raw_table_uav_unbounded = [&]() noexcept -> bool {
        for (const RootParameterLayout& param : own.parameters) {
            if (param.parameter_type != 0u)
                continue;
            bool table_unb = false;
            for (const RootDescriptorRangeLayout& range : param.ranges) {
                if (range.offset_in_descriptors_from_table_start == 0xFFFFFFFFu) {
                    if (table_unb && range.range_type == 1u && range.num_descriptors != 0u)
                        return true;
                } else {
                    table_unb = false;
                }
                if (range.num_descriptors == 0xFFFFFFFFu) {
                    table_unb = true;
                    if (range.range_type == 1u)
                        return true;
                }
            }
        }
        return false;
    };
    auto fallback_root = [&]() -> TableUavSlots {
        out_unbounded = root_unbounded;
        if (out_table_unbounded)
            *out_table_unbounded = raw_table_uav_unbounded();
        return root_uavs;
    };
    if (!dxbc || dxbc_size == 0u)
        return fallback_root();
    std::vector<FssmUsedResource> raw;
    if (!decode_fssm_used_resources(dxbc, dxbc_size, payload_index, raw))
        return fallback_root();

    uint64_t dyn_param_mask = 0u;
    std::vector<std::pair<uint8_t, uint16_t>> static_slots;
    for (const FssmUsedResource& r : raw) {
        if (r.local_rootsig || r.root_type != 3u /*DESCRIPTOR_TABLE_RANGE*/ || r.resource_type != 3u /*UAV*/)
            continue;
        if (r.orig_slot >= own.parameters.size() || r.orig_slot >= 64u ||
            own.parameters[r.orig_slot].parameter_type != 0u) {
            return fallback_root();
        }
        if (r.dynamically_indexed || (r.table_offset_dwords & 7u) != 0u || (r.table_offset_dwords / 8u) > 0xffffu) {
            dyn_param_mask |= (1ull << r.orig_slot);
            continue;
        }
        static_slots.emplace_back(r.orig_slot, uint16_t(r.table_offset_dwords / 8u));
    }

    TableUavSlots out{};
    out.known = true;
    bool table_unb = false;

    if (dyn_param_mask != 0u) {
        if (root_uavs.overflow)
            return fallback_root();
        for (size_t p = 0; p < own.parameters.size() && p < 64u; ++p) {
            if (((dyn_param_mask >> p) & 1ull) == 0u)
                continue;
            bool table_unbounded = false;
            for (const RootDescriptorRangeLayout& range : own.parameters[p].ranges) {
                if (range.offset_in_descriptors_from_table_start == 0xFFFFFFFFu) {
                    if (table_unbounded && range.range_type == 1u && range.num_descriptors != 0u)
                        table_unb = true;
                } else {
                    table_unbounded = false;
                }
                if (range.num_descriptors == 0xFFFFFFFFu) {
                    table_unbounded = true;
                    if (range.range_type == 1u)
                        table_unb = true;
                }
            }
        }
        for (uint32_t i = 0; i < root_uavs.runs; ++i) {
            const TableUavSlots::Run& run = root_uavs.run[i];
            if (run.parameter < 64u && ((dyn_param_mask >> run.parameter) & 1ull) != 0u) {
                if (out.runs >= TableUavSlots::kMaxRuns)
                    return fallback_root();
                out.run[out.runs++] = run;
            }
        }
    }

    if (!static_slots.empty()) {
        std::sort(static_slots.begin(), static_slots.end());
        static_slots.erase(std::unique(static_slots.begin(), static_slots.end()), static_slots.end());
        for (const auto& [param, slot] : static_slots) {
            bool covered = false;
            for (uint32_t i = 0; i < out.runs; ++i) {
                const TableUavSlots::Run& run = out.run[i];
                if (run.parameter == param && slot >= run.first &&
                    uint32_t(slot) < uint32_t(run.first) + uint32_t(run.count)) {
                    covered = true;
                    break;
                }
            }
            if (covered)
                continue;
            if (out.runs > 0 && out.run[out.runs - 1].parameter == param &&
                uint32_t(out.run[out.runs - 1].first) + uint32_t(out.run[out.runs - 1].count) == uint32_t(slot) &&
                out.run[out.runs - 1].count < 0xffffu) {
                ++out.run[out.runs - 1].count;
            } else if (out.runs >= TableUavSlots::kMaxRuns) {
                return fallback_root();
            } else {
                out.run[out.runs++] = {param, slot, 1u};
            }
        }
    }

    out_unbounded = table_unb || ((own.flags & kRootHeapDirectlyIndexed) != 0u);
    if (out_table_unbounded)
        *out_table_unbounded = table_unb;
    return out;
}

std::shared_ptr<SavedGraphicsDesc> make_saved_graphics_desc(const GraphicsPipelineDesc& desc) {
    auto out = std::make_shared<SavedGraphicsDesc>();
    out->desc = desc;
    out->desc.raw_root_signature = nullptr;
    ShaderProgramRef* refs[6] = {&out->desc.vs, &out->desc.hs, &out->desc.ds,
                                 &out->desc.gs, &out->desc.ps, &out->desc.ms};
    for (int i = 0; i < 6; ++i) {
        if (refs[i]->present() && refs[i]->guest_ptr && refs[i]->size_bytes > 0) {
            const auto* b = static_cast<const uint8_t*>(refs[i]->guest_ptr);
            out->stage_bytes[i].assign(b, b + refs[i]->size_bytes);
            refs[i]->guest_ptr = out->stage_bytes[i].data();
        }
    }
    switch (desc.d3d_topology_type) {
    case 1:
        out->vi_topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
        break;
    case 2:
        out->vi_topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
        break;
    default:
        out->vi_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        break;
    }
    return out;
}

GFX_MS_ABI uint32_t pso_release(XsPipelineState* self) {
    const uint32_t r = self->refs.fetch_sub(1) - 1;
    if (r == 0) {
        if (self->root)
            release_com(self->root);
        delete self;
    }
    return r;
}

std::string program_identity(const char* stage, const ShaderProgramRef& p) {
    char buf[96];
    std::snprintf(buf, sizeof buf, "%s 0x%016llx (%llu bytes)", stage, static_cast<unsigned long long>(p.hash_fnv1a),
                  static_cast<unsigned long long>(p.size_bytes));
    return buf;
}

XsPipelineState* new_pso(XsDevice* dev, std::shared_ptr<PipelineEntry> entry, void* root) {
    auto* p = new XsPipelineState();
    p->vtable = pso_vtable().data();
    p->dev = dev;
    p->entry = std::move(entry);
    if (root) {
        add_ref_com(root);
        p->root = root;
    }
    return p;
}

// One entry per description hash. The entry remembers its kind and canonical identity (its programs and, for
// compute, its root signature): a second description with the same hash and another identity is a collision, which
// stops loudly instead of handing back the other pipeline.
GplCache& ensure_gpl_cache(XsDevice* dev) {
    std::lock_guard<std::mutex> lock(dev->pso_mutex);
    if (!dev->gpl_cache)
        dev->gpl_cache = new GplCache();
    return *dev->gpl_cache;
}

std::shared_ptr<PipelineEntry> find_or_add(XsDevice* dev, uint64_t hash, bool compute, const std::string& canonical) {
    static std::atomic<uint64_t> next_unique_id{1};
    std::lock_guard<std::mutex> lock(dev->pso_mutex);
    if (!dev->gpl_cache)
        dev->gpl_cache = new GplCache();
    auto& e = dev->psos[hash];
    if (!e) {
        e = std::make_shared<PipelineEntry>();
        e->hash = hash;
        e->unique_id = next_unique_id.fetch_add(1, std::memory_order_relaxed);
        e->compute = compute;
        e->canonical = canonical;
    }
    require_same_pipeline(e->compute, e->canonical, compute, canonical, hash);
    return e;
}

PipelineRtUse spirv_uses_ray_query(const std::vector<uint32_t>& words) noexcept {
    if (words.size() < 5 || words[0] != 0x07230203u)
        return PipelineRtUse::Unknown;
    size_t i = 5;
    while (i < words.size()) {
        const uint32_t hdr = words[i];
        const uint32_t op = hdr & 0xFFFFu;
        const uint32_t wc = hdr >> 16;
        if (wc == 0 || i + wc > words.size())
            return PipelineRtUse::Unknown;
        if (op == 17u && wc >= 2) { // OpCapability
            const uint32_t cap = words[i + 1];
            if (cap == 4471u || cap == 4472u || cap == 4479u || cap == 5336u || cap == 5337u || cap == 5340u ||
                cap == 5390u)
                return PipelineRtUse::UsesRt;
        } else if (op == 10u && wc >= 2) { // OpExtension
            const auto* s = reinterpret_cast<const char*>(&words[i + 1]);
            const size_t max_len = size_t(wc - 1) * 4;
            size_t len = 0;
            while (len < max_len && s[len] != '\0')
                ++len;
            const std::string_view ext(s, len);
            if (ext.find("ray_query") != std::string_view::npos || ext.find("ray_tracing") != std::string_view::npos)
                return PipelineRtUse::UsesRt;
        } else if (op == 11u || op == 14u || op == 15u) { // OpExtInstImport / OpMemoryModel / OpEntryPoint
            break;
        }
        i += wc;
    }
    return PipelineRtUse::NoRt;
}

PipelineImageUse spirv_uses_images(const std::vector<uint32_t>& words) noexcept {
    if (words.size() < 5 || words[0] != 0x07230203u)
        return PipelineImageUse::Unknown;
    size_t i = 5;
    while (i < words.size()) {
        const uint32_t hdr = words[i];
        const uint32_t op = hdr & 0xFFFFu;
        const uint32_t wc = hdr >> 16;
        if (wc == 0 || i + wc > words.size())
            return PipelineImageUse::Unknown;
        if (op == 25u) { // OpTypeImage: [1]=ResultId, [2]=SampledType, [3]=Dim (5 == DimBuffer = VkBufferView)
            if (wc < 4u)
                return PipelineImageUse::Unknown;
            if (words[i + 3] != 5u)
                return PipelineImageUse::UsesImages;
        } else if (op == 26u || op == 27u) { // OpTypeSampler / OpTypeSampledImage
            return PipelineImageUse::UsesImages;
        } else if (op == 54u) { // OpFunction: all OpType* declarations precede the first function
            break;
        }
        i += wc;
    }
    return PipelineImageUse::NoImages;
}

// The vertex input a pipeline reads: each input the vertex program's translation states is placed at location `in.reg`
// (design 5.4: assuming location == reg for vertex inputs; `in.location` is not read) and takes the input layout's
// element of the same semantic and index, from its slot; slot 31 is the game's own
// stand-in for an input its declaration lacks (q22: 0x14086fa70), read from the layer's constant (0, 0, 0, 1), as
// float or integer by the element's class. Strides are dynamic (IASetVertexBuffers gives them). Empty `why`: done.
void vertex_input_for(const std::vector<VertexInputElementDesc>& input_elements,
                      const std::vector<StageElement>& vs_inputs,
                      std::vector<VkVertexInputBindingDescription>& bindings,
                      std::vector<VkVertexInputAttributeDescription>& attributes, uint32_t& bindings_used,
                      std::string& why) {
    auto same = [](const std::string& a, const std::string& b) {
        return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](char x, char y) {
                   return std::tolower(static_cast<unsigned char>(x)) == std::tolower(static_cast<unsigned char>(y));
               });
    };
    bindings_used = 0;
    // Resolve any D3D12_APPEND_ALIGNED_ELEMENT (0xFFFFFFFFu) offsets in input_elements declaration order if a caller
    // passed elements without first running map_graphics_pipeline_desc.
    bool has_append = false;
    for (const VertexInputElementDesc& x : input_elements)
        if (x.aligned_byte_offset == 0xFFFFFFFFu) {
            has_append = true;
            break;
        }
    std::vector<uint32_t> resolved_offsets;
    if (has_append) {
        resolved_offsets.resize(input_elements.size());
        uint32_t running_off[32]{};
        for (size_t i = 0; i < input_elements.size(); ++i) {
            const VertexInputElementDesc& x = input_elements[i];
            if (x.input_slot >= 32u) {
                resolved_offsets[i] = x.aligned_byte_offset;
                continue;
            }
            const uint32_t elem_bytes = dxgi_format_bytes_per_block(x.dxgi_format);
            uint32_t off = x.aligned_byte_offset;
            if (off == 0xFFFFFFFFu) {
                const uint32_t align = (elem_bytes <= 1u) ? 1u : (elem_bytes == 2u) ? 2u : 4u;
                off = (running_off[x.input_slot] + align - 1u) & ~(align - 1u);
            }
            resolved_offsets[i] = off;
            running_off[x.input_slot] = off + elem_bytes;
        }
    }
    for (const StageElement& in : vs_inputs) {
        const VertexInputElementDesc* e = nullptr;
        size_t e_idx = 0;
        for (size_t i = 0; i < input_elements.size(); ++i)
            if (input_elements[i].semantic_index == in.semantic_index &&
                same(input_elements[i].semantic_name, in.semantic)) {
                e = &input_elements[i];
                e_idx = i;
            }
        char buf[200];
        if (!e || e->vk_format == VK_FORMAT_UNDEFINED || e->input_slot >= 32) {
            std::snprintf(buf, sizeof buf, "the vertex program reads %s%u, which its input layout %s",
                          in.semantic.c_str(), in.semantic_index,
                          e ? "gives in a format or slot the layer cannot fetch" : "lacks");
            why = buf;
            return;
        }
        if (e->per_instance && e->instance_data_step_rate > 1) {
            std::snprintf(buf, sizeof buf, "%s%u steps every %u instances (attribute divisors are not enabled)",
                          in.semantic.c_str(), in.semantic_index, e->instance_data_step_rate);
            why = buf;
            return;
        }
        const bool standin = e->input_slot == kStandInVertexSlot;
        const bool integer = in.component_type == 1 || in.component_type == 2;
        VkFormat format = e->vk_format;
        if (standin) // the constant's own format: four 32-bit values of the input's class
            format = in.component_type == 1   ? VK_FORMAT_R32G32B32A32_UINT
                     : in.component_type == 2 ? VK_FORMAT_R32G32B32A32_SINT
                                              : VK_FORMAT_R32G32B32A32_SFLOAT;
        const uint32_t elem_offset = has_append ? resolved_offsets[e_idx] : e->aligned_byte_offset;
        attributes.push_back(
            {in.reg, e->input_slot, format, standin ? (integer ? kStandInIntegerOffset : 0u) : elem_offset});
        if (!(bindings_used & (1u << e->input_slot))) {
            bindings_used |= 1u << e->input_slot;
            bindings.push_back(
                {e->input_slot, 0,
                 e->per_instance || standin ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX});
        }
    }
}

// The pipeline store. Slots 86 and 62 decode the game's description and come here; the ahead-of-time tool (which
// builds every pipeline the game creates at boot before the game starts) calls the same two functions with
// descriptions it decoded from the shipped cache's list, so what it builds is exactly what the game's call finds.
// One entry per description hash, built once by whichever thread asks first (the game creates from job threads).
// `record`: a refusal comes back in the entry instead of stopping loudly.
// A pipeline the layer cannot build stops the run where the game creates it, unless a diagnosis run continues
// past it (GfxRuntimeConfig::continue_past_refused): then once per pipeline a loud line, and the game gets a pipeline
// state with no pipeline, whose first draw or dispatch stops (Translator::needs_program).
void record_restore_failure(XsDevice* dev, const char* kind, const std::string& id, const std::string& reason) {
    if (dev && dev->gpl_cache)
        ++dev->gpl_cache->binary_restore_failures;
    char quoted[768];
    DIAG(gpu_pipeline_restore, "key=%s kind=%s text=%s", id.c_str(), kind,
         diag::quote(quoted, sizeof quoted, reason.c_str()));
    if (FILE* f = runtime_config().log; f && f != stderr)
        std::fprintf(f, "[gfx] pipeline binary restore failed (%s %s): %s\n", kind, id.c_str(), reason.c_str());
}

uint64_t estimate_binary_bytes(const std::vector<PipelineBinaryBlob>& blobs) noexcept {
    uint64_t total = 0;
    for (const PipelineBinaryBlob& b : blobs) {
        if (b.data.size() >= 8) {
            uint32_t magic = 0;
            std::memcpy(&magic, b.data.data() + 4, 4);
            if (magic == 0xFD2FB528u) {
                uint32_t ulen = 0;
                std::memcpy(&ulen, b.data.data(), 4);
                if (ulen > 0 && ulen <= 256u * 1024u * 1024u) {
                    total += ulen;
                    continue;
                }
            }
        }
        total += b.data.size();
    }
    return total;
}

static_assert(sizeof(ComputeManifestHeader) == 16);

static_assert(sizeof(GplManifestRecord) == 40);
static_assert(sizeof(GplStagesRecord) == 56);

void record_compute_manifest(XsDevice* dev, const StoreKey& key) {
    if (!dev || !dev->gpl_cache)
        return;
    GplCache& gpl = *dev->gpl_cache;
    std::lock_guard<std::mutex> lk(gpl.manifest_mu);
    if (gpl.manifest_fd == os::kNoFd)
        return;
    if (!gpl.manifest_keys.insert(key).second)
        return;
    const uint64_t rec[2] = {key.lo, key.hi};
    if (!os::write_all(gpl.manifest_fd, rec, sizeof rec)) {
        os::close(gpl.manifest_fd);
        gpl.manifest_fd = os::kNoFd;
    }
}

void record_gpl_manifest(XsDevice* dev, const GplManifestRecord& rec) {
    if (!dev || !dev->gpl_cache)
        return;
    GplCache& gpl = *dev->gpl_cache;
    const StoreKey key{rec.key_lo, rec.key_hi};
    std::lock_guard<std::mutex> lk(gpl.gpl_manifest_mu);
    if (gpl.gpl_manifest_fd == os::kNoFd)
        return;
    if (!gpl.gpl_manifest_keys.insert(key).second)
        return;
    if (!os::write_all(gpl.gpl_manifest_fd, &rec, sizeof rec)) {
        os::close(gpl.gpl_manifest_fd);
        gpl.gpl_manifest_fd = os::kNoFd;
    }
}

namespace {

// Remembers, once per library, a used library's stages (gpl_used_stages.bin), so a later start's prewarm derives the
// aliases a draw looks it up under (library_aliases) from its used record, whichever of its stages are overridden then.
void record_gpl_library_stages(XsDevice* dev, const StoreKey& key, uint32_t kind, const LibraryStages& stages) {
    if (!dev || !dev->gpl_cache)
        return;
    GplCache& gpl = *dev->gpl_cache;
    std::lock_guard<std::mutex> lk(gpl.gpl_manifest_mu);
    if (gpl.gpl_stages_fd == os::kNoFd || !gpl.gpl_library_stages.emplace(key, stages).second)
        return;
    GplStagesRecord rec{key.lo, key.hi, {}, kind, 0u};
    for (size_t i = 0; i < stages.size(); ++i) {
        if (stages[i]) {
            rec.stage_hash[i] = *stages[i];
            rec.present |= 1u << i;
        }
    }
    if (!os::write_all(gpl.gpl_stages_fd, &rec, sizeof rec)) {
        os::close(gpl.gpl_stages_fd);
        gpl.gpl_stages_fd = os::kNoFd;
    }
}

} // namespace

void record_gpl_manifest_pr(XsDevice* dev, const GplCache::PrSlot& slot) {
    if (slot.store_key.lo == 0 && slot.store_key.hi == 0)
        return;
    record_gpl_library_stages(dev, slot.store_key, 0u, pr_library_stages(slot.prk));
    const GplManifestRecord rec{slot.store_key.lo,
                                slot.store_key.hi,
                                0u,
                                uint32_t(slot.prk.polygon_mode),
                                slot.prk.depth_clamp ? 1u : 0u,
                                slot.prk.conservative_raster,
                                slot.prk.patch_control_points,
                                0u};
    record_gpl_manifest(dev, rec);
}

void record_gpl_manifest_fs(XsDevice* dev, const GplCache::FsSlot& slot) {
    const bool has_stage = slot.fsk.has_ps || slot.fsk.quad_sample_mask;
    if (!has_stage || (slot.store_key.lo == 0 && slot.store_key.hi == 0))
        return;
    record_gpl_library_stages(dev, slot.store_key, 1u, fs_library_stages(slot.fsk));
    const GplManifestRecord rec{slot.store_key.lo,
                                slot.store_key.hi,
                                1u,
                                has_stage ? 1u : 0u,
                                uint32_t(slot.fsk.samples),
                                slot.fsk.sample_shading ? 1u : 0u,
                                slot.fsk.min_sample_shading_bits,
                                0u};
    record_gpl_manifest(dev, rec);
}

static_assert(sizeof(GplPostBootPsoRecord) == 16);

void record_gpl_post_boot_pso(XsDevice* dev, uint64_t desc_hash, uint32_t root_key) {
    if (!dev || !dev->gpl_cache || desc_hash == 0)
        return;
    GplCache& gpl = *dev->gpl_cache;
    const StoreKey key{desc_hash, uint64_t(root_key)};
    std::lock_guard<std::mutex> lk(gpl.post_boot_pso_mu);
    if (gpl.post_boot_pso_fd == os::kNoFd)
        return;
    if (!gpl.post_boot_pso_keys.insert(key).second)
        return;
    const GplPostBootPsoRecord rec{desc_hash, root_key, 0u};
    if (!os::write_all(gpl.post_boot_pso_fd, &rec, sizeof rec)) {
        os::close(gpl.post_boot_pso_fd);
        gpl.post_boot_pso_fd = os::kNoFd;
    }
}

bool try_claim_prewarmed(XsDevice* dev, const StoreKey& key, GplCache::PrewarmedCompute& out, bool wait_if_in_flight) {
    if (!dev || !dev->gpl_cache)
        return false;
    GplCache& gpl = *dev->gpl_cache;
    std::unique_lock<std::mutex> lk(gpl.prewarm_mu);
    if (wait_if_in_flight)
        gpl.prewarm_cv.wait(lk, [&] { return gpl.prewarm_in_flight.find(key) == gpl.prewarm_in_flight.end(); });
    auto it = gpl.prewarmed.find(key);
    if (it == gpl.prewarmed.end()) {
        if (wait_if_in_flight)
            gpl.prewarm_claimed.insert(key);
        return false;
    }
    out = it->second;
    gpl.prewarmed.erase(it);
    gpl.prewarm_claimed.insert(key);
    return true;
}

bool try_claim_prewarmed_pr(XsDevice* dev, const StoreKey& key, const StoreKey& alias_key, GplCache::PrewarmedPr& out,
                            bool wait_if_in_flight) {
    if (!dev || !dev->gpl_cache)
        return false;
    GplCache& gpl = *dev->gpl_cache;
    std::unique_lock<std::mutex> lk(gpl.prewarm_mu);
    if (wait_if_in_flight)
        gpl.prewarm_cv.wait(lk, [&] { return gpl.prewarm_pr_in_flight.find(key) == gpl.prewarm_pr_in_flight.end(); });
    auto it = gpl.prewarmed_pr.find(key);
    if (it == gpl.prewarmed_pr.end()) {
        if (wait_if_in_flight)
            gpl.prewarm_pr_claimed.insert(key);
        return false;
    }
    if (it->second.alias_key != alias_key) { // restored for another override state: never this caller's binary
        if (it->second.lib)
            vkDestroyPipeline(dev->ctx->device(), it->second.lib, nullptr);
        gpl.prewarmed_pr.erase(it);
        gpl.prewarm_pr_claimed.insert(key);
        return false;
    }
    out = std::move(it->second);
    gpl.prewarmed_pr.erase(it);
    gpl.prewarm_pr_claimed.insert(key);
    return true;
}

bool try_claim_prewarmed_fs(XsDevice* dev, const StoreKey& key, const StoreKey& alias_key, GplCache::PrewarmedFs& out,
                            bool wait_if_in_flight) {
    if (!dev || !dev->gpl_cache)
        return false;
    GplCache& gpl = *dev->gpl_cache;
    std::unique_lock<std::mutex> lk(gpl.prewarm_mu);
    if (wait_if_in_flight)
        gpl.prewarm_cv.wait(lk, [&] { return gpl.prewarm_fs_in_flight.find(key) == gpl.prewarm_fs_in_flight.end(); });
    auto it = gpl.prewarmed_fs.find(key);
    if (it == gpl.prewarmed_fs.end()) {
        if (wait_if_in_flight)
            gpl.prewarm_fs_claimed.insert(key);
        return false;
    }
    if (it->second.alias_key != alias_key) { // restored for another override state: never this caller's binary
        if (it->second.lib)
            vkDestroyPipeline(dev->ctx->device(), it->second.lib, nullptr);
        gpl.prewarmed_fs.erase(it);
        gpl.prewarm_fs_claimed.insert(key);
        return false;
    }
    out = it->second;
    gpl.prewarmed_fs.erase(it);
    gpl.prewarm_fs_claimed.insert(key);
    return true;
}

void refused_at_creation(PipelineEntry& e, uint64_t rip) {
    if (!runtime_config().continue_past_refused)
        stopf(rip, "%s", e.refusal.c_str());
    char quoted[900];
    DIAG(gpu_continue_past, "type=pipeline caller=%#" PRIx64 " text=%s", rip,
         diag::quote(quoted, sizeof quoted, e.refusal.c_str()));
    if (e.continued.exchange(true))
        return;
    if (FILE* f = runtime_config().log; f && f != stderr)
        std::fprintf(f, "=== DIAGNOSIS ONLY (--continue-past all): continuing past %s\n", e.refusal.c_str());
}

void capture_pr_deferred_stages(GplCache::PrSlot& slot, const GraphicsPipelineDesc& desc, bool mesh) {
    slot.deferred_stages.clear();
    auto add = [&](const char* name, const ShaderProgramRef& ref, ProgramStage st, VkShaderStageFlagBits vk) {
        if (!ref.present() || !ref.guest_ptr || !ref.size_bytes)
            return;
        const auto* b = static_cast<const uint8_t*>(ref.guest_ptr);
        slot.deferred_stages.push_back({name, st, vk, ref.hash_fnv1a, std::vector<uint8_t>(b, b + ref.size_bytes)});
    };
    if (mesh)
        add("MS", desc.ms, ProgramStage::Mesh, VK_SHADER_STAGE_MESH_BIT_EXT);
    else
        add("VS", desc.vs, ProgramStage::Vertex, VK_SHADER_STAGE_VERTEX_BIT);
    add("HS", desc.hs, ProgramStage::Hull, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT);
    add("DS", desc.ds, ProgramStage::Domain, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT);
    add("GS", desc.gs, ProgramStage::Geometry, VK_SHADER_STAGE_GEOMETRY_BIT);
}

std::shared_ptr<const std::vector<uint8_t>> retain_ps_bytecode(GplCache& gpl, const ShaderProgramRef& ps) {
    if (!ps.present())
        return {};
    std::lock_guard lock(gpl.ps_bytes_mu);
    auto& bytes = gpl.ps_bytes[{ps.hash_fnv1a, ps.size_bytes}];
    if (!bytes) {
        const auto* b = static_cast<const uint8_t*>(ps.guest_ptr);
        bytes = std::make_shared<const std::vector<uint8_t>>(b, b + ps.size_bytes);
    }
    return bytes;
}

// Two different guest shaders can translate to the same driver input. Elect one producer from content lookup
// through publication, so the others restore its binary. Unrelated keys compile independently.

struct SamplerRecord {
    HwSamplerDescriptor unindexed;
    DecodedSamplerState st;
};
constexpr char kSamplerMagic[8] = {'V', 'K', 'X', '6', 'S', 'M', 'P', 'L'};

// Beside the pipeline cache it serves (none without one: tests run with "-").
std::string sampler_order_path() {
    const std::string cache = pipeline_cache_path();
    if (cache.empty())
        return "";
    const size_t slash = cache.find_last_of("/\\");
    return (slash == std::string::npos ? std::string(".") : cache.substr(0, slash)) + "/samplers.bin";
}

} // namespace pipeline_detail

using namespace pipeline_detail;

bool replace_file_whole(const std::string& path, const void* data, size_t bytes, std::string& why) {
    // Written to a temporary file and renamed over the target only when every byte reached it: a full disk, a size
    // limit or a failed close leaves the previous file in place and no temporary behind.
    const std::string tmp = path + ".tmp";
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) {
        why = "opening " + tmp + " failed: " + std::strerror(errno);
        return false;
    }
    const bool wrote = std::fwrite(data, 1, bytes, f) == bytes;
    const int werr = errno;
    const bool closed = std::fclose(f) == 0;
    if (!wrote || !closed) {
        why = "writing " + tmp + " failed: " + std::strerror(wrote ? errno : werr);
        std::remove(tmp.c_str());
        return false;
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        why = "renaming " + tmp + " over " + path + " failed: " + ec.message();
        std::remove(tmp.c_str());
        return false;
    }
    return true;
}

UsedLibraryKeys read_used_library_keys(const std::string& dir) {
    UsedLibraryKeys out;
    auto read_all = [](const std::string& path) {
        std::vector<uint8_t> buf;
        if (FILE* fp = std::fopen(path.c_str(), "rb")) {
            std::fseek(fp, 0, SEEK_END);
            buf.resize(size_t(std::max(0L, std::ftell(fp))));
            std::fseek(fp, 0, SEEK_SET);
            if (std::fread(buf.data(), 1, buf.size(), fp) != buf.size())
                buf.clear();
            std::fclose(fp);
        }
        return buf;
    };
    auto header_is = [](const std::vector<uint8_t>& f, const char (&magic)[8], uint32_t version) {
        ComputeManifestHeader hdr{};
        return f.size() >= sizeof hdr && (std::memcpy(&hdr, f.data(), sizeof hdr), true) &&
               std::memcmp(hdr.magic, magic, 8) == 0 && hdr.version == version;
    };
    auto read_gpl = [&](const std::string& path) {
        const auto gpl_bytes = read_all(path);
        if (header_is(gpl_bytes, kGplManifestMagic, kGplManifestVersion))
            for (size_t at = sizeof(ComputeManifestHeader); at + sizeof(GplManifestRecord) <= gpl_bytes.size();
                 at += sizeof(GplManifestRecord)) {
                GplManifestRecord rec{};
                std::memcpy(&rec, gpl_bytes.data() + at, sizeof rec);
                if (rec.kind == 0)
                    out.pr.emplace_back(rec.key_lo, rec.key_hi);
                else if (rec.kind == 1)
                    out.fs.emplace_back(rec.key_lo, rec.key_hi);
            }
    };
    // gpl_used_pruned.bin decides only when it names a library: every device creation under pruning opens it with a
    // bare header (start_compute_prewarm), so a header-only, foreign-version or recordless file says nothing yet and
    // the generic gpl_used.bin of a store written without pruning stays the list (gpl_pruned false).
    if (prune_dead_exports_enabled()) {
        read_gpl(dir + "/gpl_used_pruned.bin");
        out.gpl_pruned = !out.pr.empty() || !out.fs.empty();
    }
    if (!out.gpl_pruned) {
        out.pr.clear();
        out.fs.clear();
        read_gpl(dir + "/gpl_used.bin");
    }
    if (const auto f = read_all(dir + "/compute_used.bin");
        header_is(f, kComputeManifestMagic, kComputeManifestVersion))
        for (size_t at = sizeof(ComputeManifestHeader); at + 16 <= f.size(); at += 16) {
            uint64_t k[2];
            std::memcpy(k, f.data() + at, sizeof k);
            out.cs.emplace_back(k[0], k[1]);
        }
    return out;
}

uint32_t install_sampler(XsDevice* dev, const HwSamplerDescriptor& unindexed, const DecodedSamplerState& st,
                         uint64_t rip) {
    DescriptorHeapStore& heaps = dev->ctx->descriptor_heaps();
    return heaps.sampler_for(hw_sampler_full_dedup_key(unindexed, st), [&] {
        VkSamplerHeapData data;
        decoded_sampler_to_vk_heap(st, data, rip, dev->ctx->non_seamless_cube_map_enabled());
        // GFX_TEXTURE_LOD_BIAS (developer): the title's bias plus the resolved addition, for samplers with
        // mips. The dedup key is the title's state, so the addition is fixed for the process (texture_lod_bias.h).
        if (const float add = texture_lod_bias_add(); add != 0.0f && texture_lod_bias_applies(st))
            data.info.mipLodBias = biased_lod(data.info.mipLodBias, add, dev->ctx->max_sampler_lod_bias());
        const uint32_t index = heaps.add_sampler(data);
        std::lock_guard lk(dev->sampler_file_mu);
        if (dev->sampler_fd != os::kNoFd && !dev->sampler_installing) {
            const SamplerRecord r{unindexed, st};
            if (!os::write_all(dev->sampler_fd, &r, sizeof r)) {
                os::close(dev->sampler_fd);
                dev->sampler_fd = os::kNoFd;
            }
        }
        return index;
    });
}

void close_sampler_file(XsDevice* dev) noexcept {
    if (!dev)
        return;
    std::lock_guard lk(dev->sampler_file_mu);
    if (dev->sampler_fd != os::kNoFd) {
        os::close(dev->sampler_fd);
        dev->sampler_fd = os::kNoFd;
    }
}

// Once per device: the recorded samplers installed in order, then the file kept open for new ones until device
// teardown. A file of another layout (another DecodedSamplerState) starts again.
void install_recorded_samplers(XsDevice* dev) {
    if (!dev || !dev->ctx)
        return;
    std::call_once(dev->sampler_init_once, [&] {
        const std::string path = sampler_order_path();
        if (path.empty())
            return;
        const uint32_t layout = uint32_t(sizeof(SamplerRecord));
        std::vector<uint8_t> f;
        if (FILE* fp = std::fopen(path.c_str(), "rb")) {
            std::fseek(fp, 0, SEEK_END);
            f.resize(size_t(std::max(0L, std::ftell(fp))));
            std::fseek(fp, 0, SEEK_SET);
            if (std::fread(f.data(), 1, f.size(), fp) != f.size())
                f.clear();
            std::fclose(fp);
        }
        size_t installed = 0;
        const bool ours = f.size() >= 12 && std::memcmp(f.data(), kSamplerMagic, 8) == 0 &&
                          std::memcmp(f.data() + 8, &layout, 4) == 0;
        if (ours) {
            std::lock_guard lk(dev->sampler_file_mu);
            dev->sampler_installing = true;
        }
        for (size_t at = 12; ours && at + sizeof(SamplerRecord) <= f.size(); at += sizeof(SamplerRecord), ++installed) {
            SamplerRecord r;
            std::memcpy(&r, f.data() + at, sizeof r);
            install_sampler(dev, r.unindexed, r.st, 0);
        }
        std::lock_guard lk(dev->sampler_file_mu);
        dev->sampler_installing = false;
        if (dev->sampler_fd != os::kNoFd) {
            os::close(dev->sampler_fd);
            dev->sampler_fd = os::kNoFd;
        }
        if (ours) {
            std::error_code cut;
            if ((f.size() - 12) % sizeof(SamplerRecord)) // a torn tail: cut it off
                std::filesystem::resize_file(path, 12 + installed * sizeof(SamplerRecord), cut);
            dev->sampler_fd = cut ? os::kNoFd : os::open_append(path, false);
        } else {
            dev->sampler_fd = os::open_append(path, true);
            if (dev->sampler_fd != os::kNoFd &&
                (!os::write_all(dev->sampler_fd, kSamplerMagic, 8) || !os::write_all(dev->sampler_fd, &layout, 4))) {
                os::close(dev->sampler_fd);
                dev->sampler_fd = os::kNoFd;
            }
        }
        if (FILE* log = runtime_config().log)
            std::fprintf(log, "[samplers] %zu installed in their recorded order (%s)\n", installed, path.c_str());
    });
}

// Slot 86 (0x142479a87): CreatePipelineState(&{size, stream}, riid, out)

std::string pipeline_cache_path() {
    const std::string& configured = runtime_config().pipeline_cache_path;
    if (configured == "-")
        return "";
    if (!configured.empty())
        return configured;
    std::string dir;
    if (const char* x = std::getenv("XDG_CACHE_HOME"); x && *x)
        dir = x;
    else if (const char* h = std::getenv("HOME"); h && *h)
        dir = std::string(h) + "/.cache";
    else if (const char* l = std::getenv("LOCALAPPDATA"); l && *l)
        dir = l;
    else
        return "";
    dir += "/vkx-host";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    return dir + "/vk_pipeline_cache.bin";
}

// The driver's cache is saved as pipelines accumulate, not only at release, so a run that ends without an orderly
// release (or a killed prebuild) leaves the next one at most ten seconds of builds cold. Not per pipeline count: a
// snapshot is the whole cache (157 MB after the game's warm-up of 50,456 pipelines), and one every 32 pipelines
// was three quarters of the warm-up's time. A builder that finds a snapshot being written goes on without waiting.
void save_pipeline_cache_now_and_then(XsDevice* dev) {
    constexpr int64_t kEveryNs = 10'000'000'000;
    const int64_t now =
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count();
    int64_t last = dev->last_cache_save_ns.load(std::memory_order_relaxed);
    if (last == 0) { // the first build starts the clock
        dev->last_cache_save_ns.compare_exchange_strong(last, now);
        return;
    }
    if (now - last < kEveryNs || !dev->last_cache_save_ns.compare_exchange_strong(last, now))
        return; // not due, or another builder took this turn
    save_pipeline_cache(dev);
}

void save_pipeline_cache(XsDevice* dev) {
    static std::mutex save_mutex; // one snapshot at a time; each is written to a temporary file and renamed
    std::lock_guard<std::mutex> lock(save_mutex);
    const std::string path = pipeline_cache_path();
    if (path.empty() || !dev->vk_cache)
        return;
    // Five threads build while a save runs: the cache can grow between asking its size and fetching it, and the
    // fetch then answers VK_INCOMPLETE. Ask again, with room, rather than drop the save.
    // Fetched straight after room for our header: the cache is gigabytes, and inserting the header in front copied
    // all of it again on every save.
    constexpr size_t hdr = sizeof kPipelineCacheHeader;
    std::vector<char> data;
    size_t n = 0;
    VkResult r = VK_INCOMPLETE;
    for (int tries = 0; tries < 8 && r == VK_INCOMPLETE; ++tries) {
        vkGetPipelineCacheData(dev->ctx->device(), dev->vk_cache, &n, nullptr);
        n += n / 16; // room for what is added meanwhile
        data.resize(hdr + n);
        r = vkGetPipelineCacheData(dev->ctx->device(), dev->vk_cache, &n, data.data() + hdr);
    }
    if (r != VK_SUCCESS) {
        logf("[gfx] pipeline cache: fetching its data failed (%d); the cache on disk is unchanged\n", int(r));
        return;
    }
    data.resize(hdr + n);
    std::memcpy(data.data(), kPipelineCacheHeader, hdr);
    if (std::string why; !replace_file_whole(path, data.data(), data.size(), why))
        logf("[gfx] pipeline cache: %s; the cache on disk is unchanged\n", why.c_str());
}

} // namespace host::gfx
