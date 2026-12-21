#include "gfx/anr_ui_probe.h"
#include "diag/diag.h"
#include "gfx/vk_present_internal.h"
#include "gfx/vk_submit_internal.h"

namespace host::gfx::vk_present_detail {
namespace {
// Normalized to the 4K interface plane, not to the window including its bars.
// Compare the two reported panel locations with the scene just above the map.
struct Zone {
    const char* name;
    unsigned x, y, w, h;
};
constexpr Zone regions[AnrUiProbe::zones] = {
    {"lower_left", 0, 1640, 1024, 520}, {"notification", 1408, 1024, 512, 128}, {"control", 0, 1440, 1024, 128}};

unsigned peak(uint32_t pixel, bool ten) {
    if (ten) return std::max({pixel & 1023u, (pixel >> 10) & 1023u, (pixel >> 20) & 1023u}) >> 2;
    return std::max({pixel & 255u, (pixel >> 8) & 255u, (pixel >> 16) & 255u});
}
} // namespace

void AnrUiProbe::sample(VkCommandBuffer cmd, unsigned stage, VkImage image, VkImageLayout layout,
                        uint32_t x, uint32_t y, uint32_t width, uint32_t height) const {
    using namespace vk_submit_detail;
    VkBufferImageCopy copies[samples]{};
    unsigned i = 0;
    for (const auto& region : regions) {
        for (unsigned row = 0; row < 4; ++row) {
            for (unsigned col = 0; col < 8; ++col) {
                const unsigned u = region.x + (2 * col + 1) * region.w / 16;
                const unsigned v = region.y + (2 * row + 1) * region.h / 8;
                auto& copy = copies[i];
                copy.bufferOffset = (stage * samples + i++) * sizeof(uint32_t);
                copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                copy.imageOffset = {int32_t(x + u * width / 3840), int32_t(y + v * height / 2160), 0};
                copy.imageExtent = {1, 1, 1};
            }
        }
    }
    cmd_image_barrier(cmd, layout_barrier(image, VK_IMAGE_ASPECT_COLOR_BIT, layout, layout,
                                          VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                                          VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, 1, 1));
    vkCmdCopyImageToBuffer(cmd, image, layout, slot.buffer, samples, copies);
    cmd_image_barrier(cmd, layout_barrier(image, VK_IMAGE_ASPECT_COLOR_BIT, layout, layout,
                                          VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                                          VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, 1, 1));
    cmd_copy_to_host_barrier(cmd);
}

void AnrUiProbe::report(uint64_t frame, unsigned count, VkFormat format) const {
    const auto* data = static_cast<const uint32_t*>(slot.map);
    const bool ten = format == VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    for (unsigned zone = 0; zone < zones; ++zone) {
        unsigned real_diff = 0, gen_diff = 0, black_slots = 0;
        unsigned changed = 0, transparent = 0, uncovered = 0, partial = 0, opaque_black = 0, over_alpha = 0;
        unsigned tiny = 0, partial_black = 0, ui_peak = 0, alpha_sum = 0;
        unsigned input_black = 0, real_black = 0, generated_black = 0, final_black = 0, generated_only = 0;
        for (unsigned j = 0; j < points; ++j) {
            const auto pixel = [&](unsigned stage) { return data[stage * samples + zone * points + j]; };
            const auto black = [&](unsigned stage) { return peak(pixel(stage), ten) <= 3; };
            const auto ui = pixel(Snapshot);
            const unsigned alpha = ui >> 24, rgb = peak(ui, false);
            changed += ui != pixel(Source);
            real_diff += ui != pixel(RealPlane);
            transparent += alpha == 0;
            uncovered += !alpha && rgb > 3;
            partial += alpha && alpha < 255;
            tiny += alpha == 1;
            partial_black += alpha && alpha < 255 && rgb <= 3;
            ui_peak += rgb;
            alpha_sum += alpha;
            opaque_black += alpha == 255 && rgb <= 3;
            over_alpha += rgb > alpha + 2;
            input_black += black(Input);
            real_black += black(Real);
            for (unsigned g = 1; g <= count; ++g) {
                generated_black += black(before(g));
                final_black += black(after(g));
                gen_diff += pixel(plane(g)) != pixel(RealPlane);
                if (black(after(g)) && !black(Real)) {
                    ++generated_only;
                    black_slots |= 1u << (g - 1);
                }
            }
        }
        DIAG_ALWAYS(gpu_present_info,
                    "what=anr_ui_probe frame=%llu zone=%s samples=%u generated_samples=%u snapshot_diff=%u "
                    "real_ui_diff=%u gen_ui_diff=%u gen_only_mask=0x%x "
                    "alpha0=%u alpha0_rgb=%u alpha1=%u partial=%u partial_black=%u over_alpha=%u "
                    "mean_alpha=%u mean_rgb_peak=%u opaque_black=%u input_black=%u gen_black=%u "
                    "gen_final_black=%u real_final_black=%u gen_only_black=%u format=%u",
                    static_cast<unsigned long long>(frame), regions[zone].name, points, count * points, changed,
                    real_diff, gen_diff, black_slots, transparent, uncovered, tiny, partial, partial_black,
                    over_alpha, alpha_sum / points,
                    ui_peak / points, opaque_black, input_black, generated_black,
                    final_black, real_black, generated_only, unsigned(format));
    }
}
} // namespace host::gfx::vk_present_detail
