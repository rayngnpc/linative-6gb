// The translator's pure barrier rules (gfx/barrier_rules.h).
#include "gfx/barrier_rules.h"

#include <cstdio>
#include <initializer_list>

using namespace host::gfx::xlat_detail;

namespace {
int failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

constexpr VkAccessFlags2 kHeap = VK_ACCESS_2_RESOURCE_HEAP_READ_BIT_EXT | VK_ACCESS_2_SAMPLER_HEAP_READ_BIT_EXT;
} // namespace

int main() {
    // Heap reads: added for every shader stage in the second scope, never for stages that run no shader.
    for (VkPipelineStageFlags2 s :
         {VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
          VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT,
          VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                                       VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT})
        expect(with_heap_reads(s, VK_ACCESS_2_SHADER_READ_BIT) == (VK_ACCESS_2_SHADER_READ_BIT | kHeap),
               "shader stage gets heap reads");
    for (VkPipelineStageFlags2 s :
         {VkPipelineStageFlags2(0), VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
          VK_PIPELINE_STAGE_2_HOST_BIT})
        expect(with_heap_reads(s, VK_ACCESS_2_TRANSFER_READ_BIT) == VK_ACCESS_2_TRANSFER_READ_BIT,
               "no shader stage: access unchanged");

    // Zero-fill on discard: the title's case, then each condition broken alone.
    DiscardTarget water;
    water.aux = 3u; // enhanced DISCARD
    water.access_after = kBarrierAccessUnordered;
    water.aliased = true;
    water.dxgi_format = kDxgiR11G11B10Float;
    water.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                  VK_IMAGE_USAGE_SAMPLED_BIT;
    expect(discard_needs_zero_fill(water), "aliased R11G11B10 UAV discard is zero-filled");
    auto without = [&](auto change, const char* what) {
        DiscardTarget t = water;
        change(t);
        expect(!discard_needs_zero_fill(t), what);
    };
    without([](DiscardTarget& t) { t.aux = 1u; }, "not a discard");
    without([](DiscardTarget& t) { t.aux = 2u; }, "legacy discard");
    without([](DiscardTarget& t) { t.access_after = 0x8u; }, "discard to render target");
    without([](DiscardTarget& t) { t.sync_after |= kBarrierSyncSplit; }, "split barrier");
    without([](DiscardTarget& t) { t.sync_before |= kBarrierSyncSplit; }, "split barrier (begin)");
    without([](DiscardTarget& t) { t.aliased = false; }, "own memory");
    without([](DiscardTarget& t) { t.dxgi_format = 10u; }, "R16G16B16A16_FLOAT");
    without([](DiscardTarget& t) { t.type = VK_IMAGE_TYPE_3D; }, "3D image");
    without([](DiscardTarget& t) { t.mips = 2u; }, "two mips");
    without([](DiscardTarget& t) { t.layers = 2u; }, "two layers");
    without([](DiscardTarget& t) { t.samples = 4u; }, "multisampled");
    without([](DiscardTarget& t) { t.usage &= ~VkImageUsageFlags(VK_IMAGE_USAGE_TRANSFER_DST_BIT); }, "not clearable");
    without([](DiscardTarget& t) { t.usage &= ~VkImageUsageFlags(VK_IMAGE_USAGE_STORAGE_BIT); }, "no storage");

    if (failures)
        return 1;
    std::printf("barrier_rules_test: ok\n");
    return 0;
}
