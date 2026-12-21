#pragma once

// The console's text-entry dialog drawn over the game's picture (input's text entry, host/platform/input): a box with
// the title, the description, what has been typed, any live IME preedit (underlined), and a caret. Rasterised on the
// CPU with an 8x16 bitmap font (ASCII, Latin-1/Extended-A accented letters, Greek/Cyrillic, and bordered code-point
// boxes for other scripts) and copied into the presented image after the game's picture is blitted.

#include <cstdint>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

namespace host::gfx {

class VkDeviceContext;

struct TextEntryDialog {
    std::string title, description, text;
    std::string preedit; // live IME preedit composition, rendered underlined until committed
    int32_t preedit_start = 0;
    int32_t preedit_length = 0;
};

// The dialog's pixels for an image `width` wide: RGBA8 rows, `w` by `h`, placed at (`x`, `y`) of the image. Empty when
// the image is too small to hold it.
struct DialogPixels {
    uint32_t x = 0, y = 0, w = 0, h = 0;
    std::vector<uint8_t> rgba;
};
DialogPixels rasterise_text_entry(const TextEntryDialog& dialog, uint32_t width, uint32_t height);

// Records the dialog into `cmd`: `target` is in TRANSFER_DST_OPTIMAL after a transfer write (the blit); its format
// one of the 8-bit RGBA or BGRA formats (others: nothing drawn, said once). `slot` (< 4) picks a staging buffer
// whose previous use has finished; the four live as long as the process (one device per process).
void draw_text_entry(VkDeviceContext& ctx, VkCommandBuffer cmd, VkImage target, VkFormat format, uint32_t width,
                     uint32_t height, uint32_t slot, const TextEntryDialog& dialog);

} // namespace host::gfx
