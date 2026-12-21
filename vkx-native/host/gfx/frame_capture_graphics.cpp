#include "gfx/frame_capture_internal.h"
#include "gfx/root_binding.h"
#include "gfx/translator/src/container.h"
#include "gfx/vk_backend.h"

#include <algorithm>
#include <bit>
#include <cstring>

namespace host::gfx {
using namespace frame_capture_detail;
using GraphicsLaunch = GraphicsPacketCapture::Launch;

namespace {

const char* stage_name(VkShaderStageFlagBits stage) {
    switch (stage) {
    case VK_SHADER_STAGE_VERTEX_BIT:
        return "vs";
    case VK_SHADER_STAGE_FRAGMENT_BIT:
        return "ps";
    case VK_SHADER_STAGE_MESH_BIT_EXT:
        return "ms";
    case VK_SHADER_STAGE_TASK_BIT_EXT:
        return "as";
    case VK_SHADER_STAGE_GEOMETRY_BIT:
        return "gs";
    case VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT:
        return "hs";
    case VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT:
        return "ds";
    default:
        return "unknown";
    }
}

const char* launch_name(GraphicsLaunch launch) {
    switch (launch) {
    case GraphicsLaunch::Draw:
        return "DRAW";
    case GraphicsLaunch::Indexed:
        return "DRAW_INDEXED";
    case GraphicsLaunch::Mesh:
        return "MESH";
    case GraphicsLaunch::DrawIndirect:
        return "DRAW_INDIRECT";
    case GraphicsLaunch::IndexedIndirect:
        return "DRAW_INDEXED_INDIRECT";
    case GraphicsLaunch::MeshIndirect:
        return "MESH_INDIRECT";
    }
    return "unknown";
}

bool mesh_launch(GraphicsLaunch launch) {
    return launch == GraphicsLaunch::Mesh || launch == GraphicsLaunch::MeshIndirect;
}

bool indexed_launch(GraphicsLaunch launch) {
    return launch == GraphicsLaunch::Indexed || launch == GraphicsLaunch::IndexedIndirect;
}

void print_stencil(FILE* f, const VkStencilOpState& s) {
    std::fprintf(f, "[%u,%u,%u,%u,%u,%u,%u]", s.failOp, s.passOp, s.depthFailOp, s.compareOp, s.compareMask,
                 s.writeMask, s.reference);
}

void print_attachment(FILE* f, const GraphicsPacketCapture::Attachment& a) {
    if (a.image.empty()) {
        std::fputs("null", f);
        return;
    }
    const auto bits = std::bit_cast<std::array<uint32_t, 4>>(a.clear);
    std::fprintf(f, "{\"image\":\"%s\",\"load_op\":%u,\"store_op\":%u,\"clear_bits\":[%u,%u,%u,%u]}", a.image.c_str(),
                 a.load, a.store, bits[0], bits[1], bits[2], bits[3]);
}

} // namespace

uint32_t FrameCapture::start_graphics_packet(Recording& rec, uint64_t frame, const PipelineProfileInfo& pi,
                                             uint32_t list_op, std::shared_ptr<const GraphicsPacketPipeline> pipeline,
                                             GraphicsLaunch launch) {
    if (!cfg_.dispatch_packet || !pipeline || (cfg_.packet_op != UINT32_MAX && list_op != cfg_.packet_op))
        return UINT32_MAX;
    std::vector<uint64_t> keys;
    if (cfg_.focus_shaders.size() > 1 && !cfg_.matches_focus_hash(pi.pso_hash)) {
        for (const auto& stage : pipeline->stages)
            if (cfg_.matches_focus_hash(stage.hash) && std::ranges::find(keys, stage.hash) == keys.end() &&
                claim_packet_slot(stage.hash))
                keys.push_back(stage.hash);
        if (keys.empty())
            return UINT32_MAX;
    } else {
        if (!cfg_.matches_focus_hash(pi.pso_hash) && cfg_.has_focus_shader() &&
            !std::ranges::any_of(pipeline->stages, [&](const auto& s) { return cfg_.matches_focus_hash(s.hash); }))
            return UINT32_MAX;
        uint64_t key = pi.pso_hash;
        if (cfg_.focus_shaders.size() == 1)
            key = cfg_.focus_shaders.front();
        else if (cfg_.focus_shaders.empty())
            key = cfg_.focus_shader ? cfg_.focus_shader : (pi.stage_hash[0] ? pi.stage_hash[0] : pi.pso_hash);
        if (!claim_packet_slot(key))
            return UINT32_MAX;
        keys.push_back(key);
    }
    if (!rec.capture)
        rec.capture = std::make_unique<FrameCaptureRecording>();
    rec.requires_readback = true;
    const uint32_t index = uint32_t(rec.capture->ops.size());
    auto& op = rec.capture->ops.emplace_back();
    op.kind = FrameCaptureOp::Kind::GraphicsPacket;
    op.frame = frame;
    op.draw_count = 1;
    op.list_op = list_op;
    op.pso_hash = pi.pso_hash;
    std::ranges::copy(pi.stage_hash, op.stage_hash);
    op.packet = std::make_unique<DispatchPacketData>();
    auto& packet = *op.packet;
    packet.trace.slot_budget_key = keys.front();
    packet.trace.extra_budget_keys.assign(keys.begin() + 1, keys.end());
    packet.graphics = std::make_unique<GraphicsPacketCapture>();
    packet.graphics->pipeline = std::move(pipeline);
    packet.graphics->launch = launch;
    return index;
}

void FrameCapture::record_graphics_packet_pre(Recording& rec, VkCommandBuffer cmd, uint32_t index,
                                              const RootBinder* binder, const TableUavSlots* uavs,
                                              const FrameCaptureIndirectArgs* args,
                                              const FrameCaptureIndirectArgs* count) {
    auto& op = rec.capture->ops[index];
    auto& pkt = *op.packet;
    if (!prepare_packet_trace(pkt, cmd, op.pso_hash, binder, nullptr)) {
        release_packet_trace(pkt.trace);
        op.packet.reset();
        return;
    }
    const auto& used_slots = pkt.graphics->pipeline->used_slots;
    capture_packet_pre(*rec.capture, op, cmd, args != nullptr, binder, uavs, args, nullptr, &used_slots);
    if (count) {
        auto& b = pkt.buffers.emplace_back();
        b.name = b.source = b.access = "draw_count";
        b.bytes = sizeof(uint32_t);
        b.guest_va = count->guest;
        b.device_va = count->device;
        b.vk_source = count->buffer;
        b.vk_offset = count->offset;
        b.stride = count->stride;
        packet_copy_buffer(pkt, cmd, b);
    }
}

void FrameCapture::record_graphics_packet_post(Recording& rec, VkCommandBuffer cmd, uint32_t index) {
    capture_packet_post(rec.capture->ops[index], cmd);
}

void FrameCapture::packet_copy_attachment(DispatchPacketData& pkt, VkCommandBuffer cmd, ImageView* view,
                                          VkImageAspectFlags aspect, const VkRenderingAttachmentInfo& attachment,
                                          const char* name, GraphicsPacketCapture::Attachment& out) {
    if (!view)
        return;
    out = {name, attachment.loadOp, attachment.storeOp, attachment.clearValue};
    if (pkt.trace.probe)
        return;
    auto& image = *view->image;
    auto& im = pkt.images.emplace_back();
    im.name = name;
    im.access = "attachment";
    im.image = &image;
    image.retain();
    im.image_id = image.image_id;
    im.guest_va = image.guest_va;
    im.dxgi_format = image.dxgi_format;
    im.vk_format = image.format;
    im.view_vk_format = view->key.format;
    im.image_type = image.type;
    im.view_type = view->key.type;
    im.view_aspect = aspect;
    im.width = image.width;
    im.height = image.height;
    im.depth = image.depth;
    im.layers = image.layers;
    im.mips = image.mips;
    im.base_mip = view->key.base_mip;
    im.mip_count = view->key.mip_count;
    im.base_layer = view->key.base_layer;
    im.layer_count = view->key.layer_count;
    im.writable = true;
    im.post_status = "pending";
    for (size_t i = 0; i + 1 < pkt.images.size(); ++i) {
        const auto& other = pkt.images[i];
        if (other.image == &image && other.view_aspect == aspect && other.pre_status == "ok") {
            im.pre_owner = i;
            im.pre_status = "ok";
            return;
        }
    }
    if (!packet_image_supported(image.type, image.aspects, image.samples, image.usage))
        im.pre_staging.skipped_format = true;
    else if (pkt.staging_slices < cfg_.max_slices)
        copy_mips(cmd, image, im.pre_staging, aspect);
    if (im.pre_staging.map) {
        ++pkt.staging_slices;
        im.pre_status = "ok";
    } else {
        im.pre_status = im.pre_staging.skipped_format ? "unsupported_image" : "over_budget";
        pkt.missing_reasons.push_back("image:" + im.name + ":" + im.pre_status);
    }
}

void FrameCapture::write_graphics_packet(FILE* f, const DispatchPacketData& pkt, const std::string& dir,
                                         std::vector<std::string>& missing, const PacketLaunch& launch) {
    const auto& g = *pkt.graphics;
    const auto& p = *g.pipeline;
    std::fprintf(f, "  \"packet_kind\": \"graphics\",\n  \"graphics\": {\n    \"stages\": {");
    for (size_t i = 0; i < p.stages.size(); ++i) {
        const auto& s = p.stages[i];
        const std::string name = stage_name(s.stage);
        const std::string spv = name + ".spv", desc = name + ".desc";
        if (!write_binary_file(dir + "/" + spv, s.spirv.data(), s.spirv.size() * 4) ||
            !write_binary_file(dir + "/" + desc, s.description.data(), s.description.size()))
            missing.push_back("graphics:" + name + ":stage_write_failed");
        std::fprintf(f,
                     "%s\n      \"%s\": {\"hash\":\"0x%016llx\",\"spirv_file\":\"%s\",\"desc_file\":\"%s\","
                     "\"subgroup_size\":%u,\"full_subgroups\":%u,\"specialization\":[",
                     i ? "," : "", name.c_str(), static_cast<unsigned long long>(s.hash), spv.c_str(), desc.c_str(),
                     s.subgroup_size, unsigned(s.full_subgroups));
        for (size_t j = 0; j < s.specialization.size(); ++j)
            std::fprintf(f, "%s[%u,%u]", j ? "," : "", s.specialization[j].first, s.specialization[j].second);
        const auto& root = s.root_signature;
        std::fprintf(f, "],\"root_signature\":{\"version\":%u,\"flags\":%u,\"parameters\":[", root.version, root.flags);
        for (size_t j = 0; j < root.parameters.size(); ++j) {
            const auto& param = root.parameters[j];
            std::fprintf(f, "%s{\"type\":%u,\"visibility\":%u,\"ranges\":[", j ? "," : "", param.parameter_type,
                         param.shader_visibility);
            for (size_t r = 0; r < param.ranges.size(); ++r) {
                const auto& range = param.ranges[r];
                std::fprintf(f, "%s[%u,%u,%u,%u,%u,%u]", r ? "," : "", range.range_type, range.num_descriptors,
                             range.base_shader_register, range.register_space, range.flags,
                             range.offset_in_descriptors_from_table_start);
            }
            std::fputs("]}", f);
        }
        std::fputs("]}", f);
        if (!s.container.empty()) {
            // Like the translation provider, a VS without a GS requests payload 1, but
            // single-payload containers use 0. Check only packets we actually save.
            xlat::Container parsed;
            std::string why;
            const std::string container = name + ".dxbc";
            if (!xlat::parse_container(s.container, parsed, why)) {
                missing.push_back("graphics:" + name + ":invalid_container");
            } else if (!write_binary_file(dir + "/" + container, s.container.data(), s.container.size())) {
                missing.push_back("graphics:" + name + ":container_write_failed");
            } else {
                const uint32_t payload = s.payload < parsed.fssm.size() ? s.payload : 0u;
                std::fprintf(f, ",\"container_file\":\"%s\",\"payload\":%u", container.c_str(), payload);
            }
        } else if (s.hash) {
            missing.push_back("graphics:" + name + ":container_unavailable");
        }
        std::fputc('}', f);
    }
    if (!write_binary_file(dir + "/push.bin", g.push.data(), sizeof(g.push)))
        missing.push_back("graphics:push_write_failed");
    std::fprintf(
        f,
        "\n    },\n    \"push_file\":\"push.bin\",\n    \"render_area\":[%d,%d,%u,%u],\"layers\":%u,\n    \"colors\":[",
        g.area.offset.x, g.area.offset.y, g.area.extent.width, g.area.extent.height, g.layers);
    for (size_t i = 0; i < g.colors.size(); ++i) {
        if (i)
            std::fputc(',', f);
        print_attachment(f, g.colors[i]);
    }
    std::fputs("],\n    \"depth\":", f);
    print_attachment(f, g.depth);
    std::fputs(",\"stencil\":", f);
    print_attachment(f, g.stencil);
    std::fputs(",\n    \"viewports\":[", f);
    for (size_t i = 0; i < g.viewports.size(); ++i) {
        const auto& v = g.viewports[i];
        std::fprintf(f, "%s[%.9g,%.9g,%.9g,%.9g,%.9g,%.9g]", i ? "," : "", v.x, v.y, v.width, v.height, v.minDepth,
                     v.maxDepth);
    }
    std::fputs("],\n    \"scissors\":[", f);
    for (size_t i = 0; i < g.scissors.size(); ++i) {
        const auto& v = g.scissors[i];
        std::fprintf(f, "%s[%d,%d,%u,%u]", i ? "," : "", v.offset.x, v.offset.y, v.extent.width, v.extent.height);
    }
    std::fputs("],\n    \"vertex_buffers\":[", f);
    for (size_t i = 0; i < g.vertex_slots.size(); ++i)
        std::fprintf(f, "%s{\"binding\":%u,\"buffer\":\"vb_%u\"}", i ? "," : "", g.vertex_slots[i], g.vertex_slots[i]);
    std::fputs("],\n    \"vertex_bindings\":[", f);
    for (size_t i = 0; i < g.bindings.size(); ++i) {
        const auto& v = g.bindings[i];
        std::fprintf(f, "%s[%u,%u,%u]", i ? "," : "", v.binding, v.stride, v.inputRate);
    }
    std::fputs("],\n    \"vertex_attributes\":[", f);
    for (size_t i = 0; i < p.attributes.size(); ++i) {
        const auto& v = p.attributes[i];
        std::fprintf(f, "%s[%u,%u,%u,%u]", i ? "," : "", v.location, v.binding, v.format, v.offset);
    }
    std::fprintf(f, "],\n    \"topology\":%u,\"patch_control_points\":%u,\n", g.topology, p.patch_control_points);
    if (g.has_index)
        std::fprintf(f, "    \"index_buffer\":{\"buffer\":\"index\",\"type\":%u},\n", g.index_type);
    const auto& r = g.raster;
    std::fprintf(f,
                 "    \"raster\":{\"depth_clamp\":%u,\"discard\":%u,\"polygon_mode\":%u,\"cull_mode\":%u,"
                 "\"front_face\":%u,\"depth_bias\":%u,\"bias_constant\":%.9g,\"bias_clamp\":%.9g,"
                 "\"bias_slope\":%.9g,\"line_width\":%.9g,\"depth_clip\":%d,\"conservative\":%u,"
                 "\"exact_depth_bias\":%u,\"fragment_size\":[%u,%u]},\n",
                 r.depthClampEnable, r.rasterizerDiscardEnable, r.polygonMode, r.cullMode, r.frontFace,
                 r.depthBiasEnable, r.depthBiasConstantFactor, r.depthBiasClamp, r.depthBiasSlopeFactor, r.lineWidth,
                 p.depth_clip, p.conservative_raster, p.exact_depth_bias, g.fragment_size.width,
                 g.fragment_size.height);
    const auto& m = p.multisample;
    std::fprintf(f,
                 "    \"multisample\":{\"samples\":%u,\"mask\":%u,\"sample_shading\":%u,"
                 "\"min_sample_shading\":%.9g,\"alpha_to_coverage\":%u,\"alpha_to_one\":%u},\n",
                 m.rasterizationSamples, p.sample_mask, m.sampleShadingEnable, m.minSampleShading,
                 m.alphaToCoverageEnable, m.alphaToOneEnable);
    const auto& ds = g.depth_stencil;
    std::fprintf(f,
                 "    \"depth_stencil\":{\"depth_test\":%u,\"depth_write\":%u,\"depth_compare\":%u,"
                 "\"depth_bounds\":%u,\"stencil_test\":%u,\"bounds\":[%.9g,%.9g],\"front\":",
                 ds.depthTestEnable, ds.depthWriteEnable, ds.depthCompareOp, ds.depthBoundsTestEnable,
                 ds.stencilTestEnable, ds.minDepthBounds, ds.maxDepthBounds);
    print_stencil(f, ds.front);
    std::fputs(",\"back\":", f);
    print_stencil(f, ds.back);
    std::fprintf(f,
                 "},\n    \"blend\":{\"logic_enable\":%u,\"logic_op\":%u,\"constants\":[%.9g,%.9g,%.9g,%.9g],"
                 "\"attachments\":[",
                 p.logic_enable, p.logic_op, g.blend_constants[0], g.blend_constants[1], g.blend_constants[2],
                 g.blend_constants[3]);
    for (size_t i = 0; i < g.colors.size(); ++i) {
        const auto a = i < p.blends.size() ? p.blends[i] : VkPipelineColorBlendAttachmentState{};
        std::fprintf(f, "%s[%u,%u,%u,%u,%u,%u,%u,%u]", i ? "," : "", a.blendEnable, a.srcColorBlendFactor,
                     a.dstColorBlendFactor, a.colorBlendOp, a.srcAlphaBlendFactor, a.dstAlphaBlendFactor,
                     a.alphaBlendOp, a.colorWriteMask);
    }
    std::fprintf(f, "]},\n    \"launch\":{\"op\":\"%s\"", launch_name(g.launch));
    if (pkt.indirect) {
        std::fputs(",\"indirect_buffer\":\"draw_args\"", f);
        if (std::ranges::find(pkt.buffers, "draw_count", &DispatchPacketBuffer::source) != pkt.buffers.end())
            std::fputs(",\"count_buffer\":\"draw_count\"", f);
    }
    std::fputs(",\"draws\":[", f);
    for (uint32_t i = 0; i < launch.count; ++i) {
        const auto args = launch.args(i);
        if (i)
            std::fputc(',', f);
        if (mesh_launch(g.launch)) {
            std::fprintf(f, "{\"gx\":%u,\"gy\":%u,\"gz\":%u}", args[0], args[1], args[2]);
        } else {
            if (indexed_launch(g.launch))
                std::fprintf(f,
                             "{\"index_count\":%u,\"instance_count\":%u,\"first_index\":%u,"
                             "\"vertex_offset\":%d,\"first_instance\":%u}",
                             args[0], args[1], args[2], std::bit_cast<int32_t>(args[3]), args[4]);
            else
                std::fprintf(f, "{\"vertex_count\":%u,\"instance_count\":%u,\"first_vertex\":%u,\"first_instance\":%u}",
                             args[0], args[1], args[2], args[3]);
        }
    }
    std::fputs("]}\n  },\n", f);
}

} // namespace host::gfx
