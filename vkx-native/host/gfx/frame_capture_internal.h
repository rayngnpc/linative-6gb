#pragma once

#include "gfx/frame_capture.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace host::gfx {

class RootBinder;

namespace frame_capture_detail {

struct PacketLaunch {
    std::array<uint32_t, 5> direct{};
    const uint8_t* indirect = nullptr;
    uint32_t count = 0, stride = 0, words = 3;
    bool positive_work = false;

    std::array<uint32_t, 5> args(uint32_t index) const;
};

PacketLaunch read_packet_launch(const FrameCaptureOp& op);

bool ensure_dir(const std::string& dir);
bool is_integer_format(VkFormat fmt) noexcept;
const char* survey_kind_name(SurveyOpKind k) noexcept;
uint8_t gfx10_tsharp_class(uint32_t fmt) noexcept;
uint64_t fnv1a64_mix(uint64_t h, uint64_t v) noexcept;
std::string json_escape(const std::string& s);
bool write_binary_file(const std::string& path, const void* data, size_t bytes);
void emit_barrier(VkCommandBuffer cmd, VkPipelineStageFlags2 ss, VkAccessFlags2 sa, VkPipelineStageFlags2 ds,
                  VkAccessFlags2 da);
bool read_memory(uint64_t va, void* out, size_t n) noexcept;
std::string format_focus_inputs(const RootBinder* binder, bool compute = true, bool buffers = false,
                                std::vector<FrameCaptureOp::BufferDump>* whole = nullptr, FrameCapture* views = nullptr,
                                FrameCaptureOp* draw = nullptr);

} // namespace frame_capture_detail

} // namespace host::gfx
