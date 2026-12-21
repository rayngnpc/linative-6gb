#pragma once

#include "gfx/frame_capture_graphics.h"

// Opt-in intermediate render-target and compute-UAV capture on armed frames (VkBackendConfig::capture).
// Zero overhead when disabled: Translator checks a single relaxed atomic bool once per Recording.
//
// Settings, by the environment variable a standalone tool sets them with (vk_config_env.cpp):
//   GFX_CAPTURE_DIR        Output directory for passes.tsv, targets.tsv, tonemapped previews (.ppm), and raw dumps.
//   GFX_CAPTURE_FRAME      Frame spec (same syntax as VKX_TIMELINE_FRAMES: N, A-B, busy+N, busy+A-B; default
//   busy+60). GFX_CAPTURE_MIN_DIM    Minimum max(width, height) for image readback (default 640; 0 captures all).
//   GFX_CAPTURE_MAX_MB     Staging memory budget in MiB across in-flight recordings (default 3072).
//   GFX_CAPTURE_MAX_SLICES Maximum image readbacks per armed run (default 192).
//   GFX_CAPTURE_RAW        0 = auto-dump raw on extreme values/NaN/Inf/blue-spike or shader match (default),
//                          1 = dump raw for every readback, 2 = stats + PPM only (no raw).
//   GFX_CAPTURE_RTV_ROWS   <width>x<height>:<rtv slot>:<row step>. Capture rows 0, step, 2*step, ... packed
//                          together across the whole selected attachment after each draw. Only this target is
//                          copied. rows.tsv links each draw in passes.tsv to its packed raw rows. An optional
//                          shader/index lookup records the draw's bindings.
//   GFX_CAPTURE_INDEX_SOURCES  Bit mask of entries in INDEX_LOOKUP for which to save the original guest bytes
//                          and the GPU image after the first selected draw. Requires RTV_ROWS, SHADER and INDEX_LOOKUP.
//                          source_<image>.gpu is packed by mip, then layer, with each mip aligned to four bytes.
//                          The matching .xg is the 0x38-byte guest resource description; .guest is its tiled bytes.
//   GFX_CAPTURE_CULL_REFS  Optional with CULL_DRAWS: table.slot:param.word:stride:mask:MiB. The first DWORD
//                          of the table slot gives the start byte in the buffer indexed by the root constant.
//                          Each X workgroup uses one stride-byte record. Its first DWORD & mask selects a heap
//                          buffer. Save both levels of data as seen on the GPU, before the dispatch.
//   GFX_CAPTURE_CULL_REF_OP Optional list operation ordinal for the larger CULL_REFS payload only.
//   GFX_CAPTURE_CULL_DRAWS Comma-separated hex mesh pipeline/stage hashes. With GFX_CAPTURE_SHADER naming a
//                          compute shader, snapshot its sampled mip chains before dispatch, its table buffer UAVs
//                          after dispatch, and each selected indirect mesh argument range before the draw. The
//                          inputs_<seq>.txt manifest describes cull_<seq>_*.bin (little endian); passes.tsv joins
//                          operations to queue, submission, frame and stages. SRV files contain the whole 2D
//                          image in mip, then layer order (each mip starts on a 4-byte boundary). UAV files contain
//                          the complete bound buffer view. Indirect argument files retain the guest's record stride.
//                          Missing backings and skipped readbacks appear in the manifest.
//   GFX_CAPTURE_SHADER     Optional 64-bit hex hash (0x...): force raw dump and also capture pre-dispatch UAVs,
//                          bound SRV images, and root/table descriptor bytes for dispatches matching this hash.
//   GFX_CAPTURE_SURVEY     1 = opt-in lightweight Stage 6A survey mode (default OFF; zero overhead when off). Collects
//                          one compact event per effective draw/dispatch and interns the sorted projection of actually
//                          used fixed descriptor slots into survey_schemas.tsv / survey_events.tsv /
//                          survey_transitions.tsv / survey_summary.json under a strict serialized-byte budget (no
//                          pixel/buffer dumps unless GFX_CAPTURE_IMAGES=1).
//   GFX_CAPTURE_SURVEY_MAX_BYTES  Serialized byte budget for survey mode (default 10485760 = 10 MiB; truncation
//   visible). GFX_CAPTURE_PACKET     1 = opt-in closed dispatch and graphics draw packet mode (default OFF). Captures
//   full
//                          execution-order inputs + outputs into packet_<seq>/manifest.json + binary blobs with
//                          explicit completeness checks (missing backing / budget skip / unclosed bindless).
//   GFX_CAPTURE_PACKET_MAX Maximum operations captured as packets per armed run (default 4).
//   GFX_CAPTURE_PACKET_OP  Optional list_op filter for packet capture (default any).

#include "gfx/desc/hw_descriptors.h"

#include <vulkan/vulkan.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gfx/vk_config.h"

namespace host::gfx {

class VkDeviceContext;
class Image;
struct ImageView;
struct Recording;
struct PipelineProfileInfo;
struct RootLayout;
struct ShaderUsedTableSlots;
struct TableUavSlots;
class RootBinder;

enum class SurveyOpKind : uint8_t {
    Draw = 1,
    DrawIndirect = 2,
    MeshDirect = 3,
    MeshIndirect = 4,
    Dispatch = 5,
    DispatchIndirect = 6,
};

enum SurveyUnknownFlags : uint32_t {
    kSurveyUnkNone = 0,
    kSurveyUnkNoBinder = 1u << 0,
    kSurveyUnkNoLayout = 1u << 1,
    kSurveyUnkHeapUnreadable = 1u << 2,
    kSurveyUnkIndirectDims = 1u << 3,
    kSurveyUnkBindlessDynamic = 1u << 4,
    kSurveyUnkTruncatedSlots = 1u << 5,
    kSurveyUnkMissingOwner = 1u << 6,
};

struct SurveyEvent {
    SurveyOpKind kind = SurveyOpKind::Draw;
    uint64_t frame = 0;
    uint32_t list_op = 0;
    std::string scene;
    uint64_t pso_hash = 0;
    uint64_t stage_hash[3] = {};
    uint32_t root_key = 0;
    uint32_t root_flags = 0;
    uint32_t dim[3] = {};
    uint32_t wg[3] = {};
    uint64_t table_va_hash = 0;
    uint64_t first_table_va = 0;
    uint32_t slot_count = 0;
    uint32_t unknown_flags = 0;
    std::string schema_spec;
};

struct FrameCaptureSlice {
    enum class Role : uint8_t { Rtv = 0, Uav = 1, UavPre = 2, Srv = 3 };
    Role role = Role::Rtv;
    uint32_t slot = 0;
    uint64_t image_id = 0;
    uint64_t guest_va = 0;
    uint32_t dxgi_format = 0;
    VkFormat vk_format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mip = 0;
    uint32_t layer = 0;
    uint32_t bpp = 0;
    uint64_t bytes = 0;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* map = nullptr;
    bool skipped_budget = false;
    bool skipped_format = false;
    int32_t patch_x = -1, patch_y = -1; // a watch patch's corner in the image's mip, or -1 for the whole image
    VkFormat view_vk_format = VK_FORMAT_UNDEFINED; // the bound view's format (the image's may differ)
    uint8_t view_swizzle[4] = {};                  // the bound view's component swizzle (0 = identity)
};

struct DispatchPacketBufferSpan {
    VkBuffer vk_source = VK_NULL_HANDLE;
    VkDeviceSize vk_offset = 0;
    uint64_t device_va = 0;
    uint64_t bytes = 0;
    FrameCaptureSlice staging;
};

struct DispatchPacketBuffer {
    std::string name;
    std::string source; // "root_view", "table_slot", "heap_slot", "resource_heap", "sampler_heap", "dispatch_args"
    std::string access; // "cbv", "srv", "uav", "heap", "indirect"
    uint32_t param_index = 0;
    uint32_t slot_index = 0;
    uint64_t guest_va = 0;
    uint64_t device_va = 0;
    uint32_t stride = 0;
    uint32_t num_records = 0;
    uint32_t word3 = 0;
    uint64_t bytes = 0;
    VkBuffer vk_source = VK_NULL_HANDLE;
    VkDeviceSize vk_offset = 0;
    size_t pre_span = SIZE_MAX;
    uint64_t pre_span_offset = 0;
    bool writable = false;
    std::string pre_status = "pending";
    std::string post_status = "none";
    FrameCaptureSlice post_staging;
};

struct DispatchPacketImage {
    std::string name;
    std::string access; // "srv" or "uav"
    uint32_t param_index = 0;
    uint32_t slot_index = 0;
    uint32_t heap_index = 0;
    uint32_t descriptor_word = UINT32_MAX; // slot_index is absolute when this is set
    uint64_t view_generation = 0;
    bool replaced = false;
    Image* image = nullptr; // retained until recording release
    uint64_t image_id = 0;
    uint64_t guest_va = 0;
    uint32_t dxgi_format = 0;
    VkFormat vk_format = VK_FORMAT_UNDEFINED;
    VkFormat view_vk_format = VK_FORMAT_UNDEFINED;
    VkImageType image_type = VK_IMAGE_TYPE_MAX_ENUM;
    VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_2D;
    VkImageAspectFlags view_aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    uint32_t width = 0, height = 0, depth = 1, layers = 1, mips = 1;
    uint32_t base_mip = 0, mip_count = 1, base_layer = 0, layer_count = 1;
    uint8_t swizzle[4] = {};
    bool writable = false;
    std::string pre_status = "pending";
    std::string post_status = "none";
    FrameCaptureSlice pre_staging;
    FrameCaptureSlice post_staging;
    size_t pre_owner = SIZE_MAX, post_owner = SIZE_MAX;
};

struct DispatchPacketRootParam {
    uint32_t index = 0;
    uint32_t type = 0;
    uint64_t value = 0;
    uint64_t table_offset = UINT64_MAX;
    std::vector<uint32_t> constants;
};

struct DispatchPacketRange {
    uint64_t guest_va = 0;
    uint64_t device_va = 0;
    uint64_t bytes = 0;
};

// Sort and merge overlapping/adjacent BDA ranges that share the same (device_va - guest_va) delta.
void coalesce_bda_ranges(std::vector<DispatchPacketRange>& ranges);

using PacketHeapTraceKey = std::tuple<uint64_t, uint64_t, uint64_t>; // PSO, guest heap base and extent

struct DispatchPacketTrace {
    FrameCaptureSlice staging;
    VkDeviceAddress address = 0;
    PacketHeapTraceKey key{};
    bool probe = false;
    bool dispatched = false;
    uint64_t slot_budget_key = 0;
    bool retired = false;
    std::vector<uint64_t> extra_budget_keys;
    std::vector<uint32_t> expected_slots;
    // Inclusive resource-heap slot ranges owned by this dispatch's root tables or bound buffer data.
    std::vector<std::pair<uint32_t, uint32_t>> ignored_slot_ranges;
    // Resource-heap slots outside ignored_slot_ranges actually touched during this dispatch.
    std::vector<uint32_t> touched_slots;
};

struct DispatchPacketData {
    std::unique_ptr<GraphicsPacketCapture> graphics;
    std::string scene;
    uint32_t root_key = 0;
    uint32_t root_flags = 0;
    bool used_slots_filtered = false;
    bool table_form = false;
    bool indirect = false;
    uint32_t indirect_count = 0;
    uint32_t indirect_stride = 0;
    uint64_t res_heap_game_va = 0;
    uint64_t res_heap_final_va = 0;
    uint64_t res_heap_bytes = 0;
    uint64_t smp_heap_game_va = 0;
    uint64_t smp_heap_final_va = 0;
    uint64_t smp_heap_bytes = 0;
    DispatchPacketTrace trace;
    // CPU descriptors used for backing lookup, keyed by offset in the execution-ordered heap snapshot.
    std::map<uint64_t, HwDescriptorSlot> heap_descriptors;
    std::set<uint64_t> table_descriptor_offsets;
    uint32_t staging_slices = 0;
    std::vector<DispatchPacketRootParam> root_params;
    std::vector<DispatchPacketBufferSpan> pre_spans;
    std::vector<DispatchPacketBuffer> buffers;
    size_t resource_heap_buffer = SIZE_MAX;
    std::vector<DispatchPacketImage> images;
    std::vector<DispatchPacketRange> bda_ranges;
    std::vector<std::string> missing_reasons;
    std::multimap<uint32_t, std::string> heap_missing_reasons;

    void missing(std::string reason, uint32_t heap_slot = UINT32_MAX) {
        if (heap_slot == UINT32_MAX)
            missing_reasons.push_back(std::move(reason));
        else
            heap_missing_reasons.emplace(heap_slot, std::move(reason));
    }
};

struct FrameCaptureViewRef {
    uint32_t slot = 0;
    uint64_t image_id = 0;
    uint64_t guest_va = 0;
    uint32_t dxgi_format = 0;
    VkFormat vk_format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mip = 0;
    uint32_t layer = 0;
};

struct FrameCaptureIndirectArgs {
    VkBuffer buffer;
    uint64_t offset, guest, device;
    uint32_t count, stride;
};

namespace frame_capture_detail {
struct PacketLaunch;
}

enum class CapturePipeMode : uint8_t {
    Generic = 0,
    Direct = 1,
    Pgo = 2,
    GenericFallback = 3,
    Trace = 4,
};

struct FrameCaptureExecMeta {
    uint32_t owner_segment = UINT32_MAX;
    CapturePipeMode pipe_mode = CapturePipeMode::Generic;
    bool override_active = false;
    uint32_t direct_override_fallbacks = 0;
    bool batched_disabled = false;
    bool barriers_forced_conservative = false;
};

struct FrameCaptureOp {
    enum class Kind : uint8_t {
        RenderPass = 1,
        Dispatch = 2,
        DispatchIndirect = 3,
        DrawInputs = 4,
        MeshArguments = 5,
        GraphicsPacket = 6
    };
    Kind kind = Kind::RenderPass;
    uint64_t frame = 0;
    uint32_t draw_count = 0;
    uint64_t pso_hash = 0;
    uint64_t stage_hash[3] = {};
    uint32_t extra_ps_count = 0;
    uint64_t extra_ps_hash[4] = {};
    uint32_t dim[3] = {};
    uint32_t wg[3] = {};
    uint32_t ext_w = 0;
    uint32_t ext_h = 0;
    uint32_t rtv_count = 0;
    bool has_dsv = false;
    bool focus_match = false;
    uint32_t list_op = 0;
    FrameCaptureExecMeta exec_meta{};
    std::vector<FrameCaptureSlice> slices;
    std::vector<FrameCaptureViewRef> srvs;
    std::string focus_inputs_text;
    // A focus draw's buffers, whole, where they are at most a mebibyte: (table slot, address, bytes) written as
    // buf_<seq>_<slot>.bin.
    struct BufferDump {
        uint32_t slot = 0;
        uint64_t address = 0;
        std::vector<uint8_t> bytes;
    };
    std::vector<BufferDump> focus_buffers;
    struct TextureSource {
        Image* image = nullptr; // retained until this recording retires or is discarded
        FrameCaptureSlice gpu;
        std::vector<uint8_t> guest;
    };
    std::vector<TextureSource> sources;
    struct GpuDump {
        std::string name;
        uint64_t guest = 0, device = 0, bytes = 0;
        VkBuffer source = VK_NULL_HANDLE;
        VkDeviceSize offset = 0;
        bool after_dispatch = false, packed_refs = false;
        FrameCaptureSlice staging;
    };
    std::vector<GpuDump> gpu_dumps;
    std::unique_ptr<DispatchPacketData> packet;
};

struct FrameCaptureRecording {
    std::vector<FrameCaptureOp> ops;
    std::vector<SurveyEvent> survey_events;
    FrameCaptureSlice readable_views;
    uint32_t readable_count = 0;
    std::atomic<bool> written{false};
};

class FrameCapture {
  public:
    // A compute packet must carry its own original shader, not a local corpus ID.
    void remember_compute_program(uint64_t hash, const void* bytes, size_t size);
    FrameCapture() = default;
    ~FrameCapture() = default;
    FrameCapture(const FrameCapture&) = delete;
    FrameCapture& operator=(const FrameCapture&) = delete;

    // Reads GFX_CAPTURE_* environment variables. No-op when GFX_CAPTURE_DIR is unset.
    void init(VkDeviceContext* ctx);
    // Programmatic enable for tests (avoids process-global env races).
    bool configure(VkDeviceContext* ctx, const FrameCaptureConfig& cfg);
    void shutdown();

    bool enabled() const noexcept { return enabled_.load(std::memory_order_relaxed); }
    bool tracks_buffer_views() const noexcept { return tracks_buffer_views_.load(std::memory_order_relaxed); }
    bool armed(uint64_t& out_frame) const noexcept {
        if (!armed_.load(std::memory_order_relaxed) && !trigger_live_.load(std::memory_order_relaxed))
            return false;
        out_frame = current_frame_.load(std::memory_order_relaxed);
        return true;
    }

    // Packets on trigger (FrameCaptureConfig::packet_trigger): arms the next `packet_trigger` executions of the
    // program whose stage (or, without one, pipeline) hash is `program`, within packet_max_dispatches packets per
    // program a run. Returns "armed", "budget" (that program's packets are spent) or "off" (no trigger capture).
    const char* arm_packet_trigger(uint64_t program);

    // Called from VkDeviceContext::present() once per presented frame.
    void on_present(uint64_t next_frame, uint64_t busy_base) noexcept;
    // Interactive hotkey trigger (F9): arms the next `count` frames, resets per-burst slice and packet budgets
    // (preserving monotonic output sequence numbers), and appends a metadata row to `<dir>/bursts.tsv`.
    // No-op if FrameCapture is not enabled.
    void arm_next_frames(uint32_t count, uint32_t backbuffer_frames = 0, bool conservative_barriers = false) noexcept;
    // Latest verified PRESENT frame and world/busy base frame (updated unconditionally on every present).
    void present_progress(uint64_t& out_frame, uint64_t& out_busy_base) const noexcept {
        out_frame = last_present_frame_.load(std::memory_order_relaxed);
        out_busy_base = last_busy_base_.load(std::memory_order_relaxed);
    }
    // Active scene cue label (set by input_script scene cues for survey & packet attribution).
    void set_active_scene(const std::string& label, uint64_t present_frame = 0, uint64_t busy_base = UINT64_MAX,
                          bool reached = true);
    std::string active_scene() const;

    // Lightweight survey hooks (zero GPU copies; no-op unless cfg_.survey is enabled).
    void record_survey_draw(Recording& rec, uint64_t frame, SurveyOpKind kind, const PipelineProfileInfo& pi,
                            const RootBinder* binder, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t list_op);
    void record_survey_compute(Recording& rec, uint64_t frame, bool indirect, const PipelineProfileInfo& pi,
                               const uint32_t dim[3], const uint32_t wg[3], const RootBinder* binder,
                               const TableUavSlots* shader_uavs, uint32_t list_op);

    // Records a graphics render pass right after vkCmdEndRendering.
    void record_render_pass(Recording& rec, VkCommandBuffer cmd, uint64_t frame, uint32_t draw_count,
                            const PipelineProfileInfo& first_pi, const uint64_t* extra_ps, uint32_t extra_ps_count,
                            ImageView* const* rtvs, uint32_t rtv_count, ImageView* dsv, VkExtent2D ext,
                            const FrameCaptureExecMeta* exec_meta = nullptr);

    // Optional pre-dispatch hook: captures SRVs + pre-dispatch UAVs + root/table bytes when shader matches
    // focus_shader. Returns index into rec.capture->ops (or UINT32_MAX if no op was pre-created).
    // A draw of the focus program: its root values, its tables' words and the first bytes of every buffer its
    // tables name, as the CPU's memory holds them when the draw is translated (inputs_<seq>.txt). Up to
    // kFocusDrawsARecording draws a recording.
    // A buffer view was written with this final (device) address for these bytes of the game's memory: what lets
    // the input dump read a buffer a table names, since tables hold final addresses.
    void note_buffer_view(uint64_t final_address, uint64_t game_va, uint64_t bytes);
    // Read the physical frames for a GPU arena alias, or the CPU mapping for other guest addresses.
    bool read_guest_bytes(uint64_t va, uint8_t* out, size_t bytes) const;
    // The game's address for a final address a buffer view was made with, or 0.
    uint64_t game_address_of(uint64_t final_address) const;
    // The texture an image descriptor (T#, the eight words of a table slot) names at this moment: its heap index,
    // whether that index was handed to another image since (replaced), and the live image and view behind it (picture2:
    // which texture a draw actually sampled). Empty when the words are not an image descriptor.
    std::string describe_image_descriptor(const uint32_t w[8]) const;
    void note_index_source(FrameCaptureOp& op, const uint32_t words[8]);
    const FrameCaptureConfig& config() const noexcept { return cfg_; }
    static constexpr uint32_t kFocusDrawsARecording = 24;
    void record_draw_inputs(Recording& rec, uint64_t frame, const PipelineProfileInfo& pi, const RootBinder* binder,
                            bool every = false);
    // Whether draws into these targets are taken one by one (FrameCaptureConfig::watch_draws).
    bool watches_draws_into(ImageView* const* rtvs, uint32_t count) const noexcept;

    bool needs_compute_views(const PipelineProfileInfo& pi) const {
        if (cfg_.dispatch_packet && matches_packet_target(pi))
            return true;
        if (cfg_.survey && !cfg_.capture_images && cfg_.cull_draws.empty() && !cfg_.dispatch_packet)
            return false;
        return cfg_.cull_draws.empty() || matches_focus(pi);
    }
    bool captures_refs_at(uint32_t list_op) const {
        return cfg_.refs.mib && (cfg_.ref_op == UINT32_MAX || list_op == cfg_.ref_op);
    }
    bool captures_mesh_args(const PipelineProfileInfo& pi) const;
    void record_mesh_args(Recording& rec, VkCommandBuffer cmd, uint64_t frame, const PipelineProfileInfo& pi,
                          const FrameCaptureIndirectArgs& args, uint32_t list_op);

    uint32_t record_compute_pre(Recording& rec, VkCommandBuffer cmd, uint64_t frame, bool indirect,
                                const PipelineProfileInfo& pi, const uint32_t dim[3], const uint32_t wg[3],
                                const std::vector<std::pair<uint32_t, ImageView*>>& uavs,
                                const std::vector<std::pair<uint32_t, ImageView*>>& srvs, const RootBinder* binder,
                                const TableUavSlots* shader_uavs = nullptr, uint32_t list_op = 0,
                                const FrameCaptureIndirectArgs* args = nullptr, const RootLayout* own_layout = nullptr,
                                const ShaderUsedTableSlots* used_slots = nullptr,
                                const FrameCaptureExecMeta* exec_meta = nullptr);

    uint32_t start_graphics_packet(Recording& rec, uint64_t frame, const PipelineProfileInfo& pi, uint32_t list_op,
                                   std::shared_ptr<const GraphicsPacketPipeline> pipeline,
                                   GraphicsPacketCapture::Launch launch);
    void record_graphics_packet_pre(Recording& rec, VkCommandBuffer cmd, uint32_t op_index, const RootBinder* binder,
                                    const TableUavSlots* uavs, const FrameCaptureIndirectArgs* args,
                                    const FrameCaptureIndirectArgs* count = nullptr);
    void record_graphics_packet_post(Recording& rec, VkCommandBuffer cmd, uint32_t op_index);
    void packet_copy_buffer(DispatchPacketData& packet, VkCommandBuffer cmd, DispatchPacketBuffer& buffer);
    void packet_copy_attachment(DispatchPacketData& packet, VkCommandBuffer cmd, ImageView* view,
                                VkImageAspectFlags aspect, const VkRenderingAttachmentInfo& attachment,
                                const char* name, GraphicsPacketCapture::Attachment& out);
    static DispatchPacketTrace* packet_trace(Recording& rec, uint32_t pre_op_idx);

    // Records a compute dispatch right after vkCmdDispatch / vkCmdDispatchIndirect (+ twin sync).
    void record_compute_post(Recording& rec, VkCommandBuffer cmd, uint32_t pre_op_idx, uint64_t frame, bool indirect,
                             const PipelineProfileInfo& pi, const uint32_t dim[3], const uint32_t wg[3],
                             const std::vector<std::pair<uint32_t, ImageView*>>& uavs,
                             const std::vector<std::pair<uint32_t, ImageView*>>& srvs,
                             const FrameCaptureExecMeta* exec_meta = nullptr);

    // Called on the completion thread after the recording's GPU work retires.
    void finish_recording(Recording& rec, uint32_t vk_queue, uint64_t vk_serial);

    // Called from VkDeviceContext::reset_recording() once the recording is idle.
    void release_recording(Recording& rec);

    // Pixel format decode and packet image classification helpers exposed for unit tests.
    static uint32_t format_texel_bytes(VkFormat fmt) noexcept;
    static void decode_texel(VkFormat fmt, const uint8_t* px, float out[4]) noexcept;
    static const char* image_type_name(VkImageType type) noexcept;
    static const char* image_aspect_name(VkImageAspectFlags aspect) noexcept;
    static bool packet_image_supported(VkImageType type, VkImageAspectFlags aspects, uint32_t samples,
                                       VkImageUsageFlags usage) noexcept;

  private:
    bool open_outputs(const FrameCaptureConfig& cfg);
    void parse_frame_spec(const std::string& spec);
    bool is_target_frame(uint64_t frame, uint64_t busy_base) const noexcept;
    bool matches_focus(const PipelineProfileInfo& pi) const noexcept;
    bool matches_packet_target(const PipelineProfileInfo& pi) const noexcept;
    SurveyEvent build_survey_event(SurveyOpKind kind, bool compute, uint64_t frame, const PipelineProfileInfo& pi,
                                   const uint32_t dim[3], const uint32_t wg[3], const RootBinder* binder,
                                   const TableUavSlots* shader_uavs, uint32_t list_op) const;
    void write_survey_recording_locked(const FrameCaptureRecording& rec, uint32_t vk_queue, uint64_t vk_serial);
    void write_survey_summary_locked();
    bool prepare_packet_trace(DispatchPacketData& pkt, VkCommandBuffer cmd, uint64_t pso_hash, const RootBinder* binder,
                              const RootLayout* own_layout);
    bool retire_packet_trace(FrameCaptureOp& op, bool positive_work);
    void release_packet_trace(DispatchPacketTrace& trace);
    void release_packet_budget(const DispatchPacketTrace& trace);
    void write_graphics_packet(FILE* f, const DispatchPacketData& pkt, const std::string& dir,
                               std::vector<std::string>& missing, const frame_capture_detail::PacketLaunch& launch);
    bool copy_packet_span(DispatchPacketData& pkt, VkCommandBuffer cmd, VkBuffer vk_source, VkDeviceSize vk_offset,
                          uint64_t device_va, uint64_t bytes, size_t& out_span, uint64_t& out_offset);
    void flush_packet_pre_buffers(DispatchPacketData& pkt, VkCommandBuffer cmd);
    void capture_packet_pre(FrameCaptureRecording& rec, FrameCaptureOp& op, VkCommandBuffer cmd, bool indirect,
                            const RootBinder* binder, const TableUavSlots* shader_uavs,
                            const FrameCaptureIndirectArgs* args, const RootLayout* own_layout,
                            const ShaderUsedTableSlots* used_slots);
    void capture_packet_post(FrameCaptureOp& op, VkCommandBuffer cmd);
    void write_dispatch_packet_locked(uint64_t seq, const Recording& rec, const FrameCaptureOp& op, uint32_t vk_queue,
                                      uint64_t vk_serial, const frame_capture_detail::PacketLaunch& launch);

    FrameCaptureSlice capture_view(VkCommandBuffer cmd, FrameCaptureSlice::Role role, uint32_t slot, ImageView* v,
                                   bool force_capture);
    bool allocate_slice(FrameCaptureSlice& s, uint64_t bytes, VkBufferUsageFlags usage = 0);
    bool allocate_bounded_slice(FrameCaptureSlice& s, uint64_t bytes, VkBufferUsageFlags usage = 0,
                                uint64_t max_bytes = 0);
    void copy_indirect_args(VkCommandBuffer cmd, FrameCaptureOp& op, const char* name,
                            const FrameCaptureIndirectArgs& args);
    void copy_cull_buffer(VkCommandBuffer cmd, FrameCaptureOp::GpuDump& dump);
    bool init_cull_refs();
    void prepare_readable_views(FrameCaptureRecording& rec, const RootBinder& binder);
    void capture_refs(FrameCaptureRecording& rec, FrameCaptureOp& op, VkCommandBuffer cmd, const RootBinder& binder,
                      const FrameCaptureIndirectArgs* args);
    FrameCaptureOp::GpuDump buffer_dump(FrameCaptureRecording& rec, const uint32_t words[8], std::string name);
    void note_cull_buffers(FrameCaptureRecording& rec, FrameCaptureOp& op, VkCommandBuffer cmd,
                           const RootBinder* binder, const TableUavSlots* shader_uavs);
    void copy_mips(VkCommandBuffer cmd, Image& img, FrameCaptureSlice& dst,
                   VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT);
    void copy_source(VkCommandBuffer cmd, FrameCaptureOp::TextureSource& source);
    void free_slice(FrameCaptureSlice& s);

    VkDeviceContext* ctx_ = nullptr;
    VkPipeline refs_pipeline_ = VK_NULL_HANDLE;
    FrameCaptureConfig cfg_{};
    bool claimed_global_ = false;
    std::atomic<bool> enabled_{false};
    std::atomic<bool> tracks_buffer_views_{false};
    std::atomic<bool> armed_{false};
    std::atomic<uint32_t> hotkey_frames_remaining_{0};
    std::atomic<uint64_t> current_frame_{0};
    std::atomic<uint64_t> last_present_frame_{0};
    std::atomic<uint64_t> last_busy_base_{UINT64_MAX};
    mutable std::mutex scene_mutex_;
    std::string active_scene_ = "default";
    uint64_t active_scene_frame_ = 0;
    uint64_t active_scene_busy_base_ = UINT64_MAX;
    bool active_scene_reached_ = true;

    std::vector<std::pair<uint64_t, uint64_t>> ranges_;
    std::vector<std::pair<uint64_t, uint64_t>> busy_ranges_;
    mutable std::mutex views_mutex_;
    std::map<uint64_t, std::pair<uint64_t, uint64_t>> buffer_views_; // final address -> (game address, bytes)
    double time_s_ = -1.0;                                           // "t+S" in the frame spec, or below zero
    std::atomic<uint64_t> time_frame_{UINT64_MAX}; // the frame that spec chose, once the time has passed
    const std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
    bool all_frames_ = false;

    std::atomic<uint64_t> in_flight_bytes_{0};
    std::atomic<uint32_t> slices_taken_{0};
    std::atomic<uint32_t> raw_dumps_written_{0};
    std::atomic<uint64_t> seq_{0};
    std::atomic<uint32_t> packets_taken_{0};
    mutable std::mutex packet_budget_mutex_;
    std::unordered_map<uint64_t, uint32_t> packets_taken_by_shader_;
    std::unordered_set<uint64_t> zero_work_packets_; // guarded by io_mutex_
    bool claim_packet_slot(uint64_t key);
    void release_packet_slot(uint64_t key);
    bool triggered(uint64_t key) const;
    std::atomic<bool> trigger_live_{false};               // some program has triggered executions left
    std::unordered_map<uint64_t, uint32_t> trigger_left_; // guarded by packet_budget_mutex_

    struct HeapTraceHistory {
        bool initialized = false;
        bool probing = false;
        uint32_t escaped_retries = 0;
        std::set<uint32_t> slots;
    };
    std::mutex heap_trace_mutex_;
    std::map<PacketHeapTraceKey, HeapTraceHistory> heap_trace_history_;
    std::mutex budget_mutex_;
    std::mutex source_mutex_;
    std::unordered_set<uint64_t> source_images_;
    std::mutex io_mutex_;
    std::map<uint64_t, std::vector<uint8_t>> compute_programs_; // guarded by io_mutex_
    FILE* passes_file_ = nullptr;
    FILE* targets_file_ = nullptr;
    FILE* bursts_file_ = nullptr;
    uint32_t burst_seq_ = 0;
    // Stage 6A survey state (guarded by io_mutex_).
    FILE* survey_events_file_ = nullptr;
    FILE* survey_schemas_file_ = nullptr;
    FILE* survey_transitions_file_ = nullptr;
    uint64_t survey_seq_ = 0;
    uint64_t survey_serialized_bytes_ = 0;
    uint64_t survey_total_events_ = 0;
    uint64_t survey_complete_events_ = 0;
    uint64_t survey_incomplete_events_ = 0;
    uint64_t survey_truncated_events_ = 0;
    uint64_t survey_transitions_count_ = 0;
    uint64_t survey_same_addr_mutations_ = 0;
    bool survey_truncated_ = false;
    std::unordered_map<std::string, uint32_t> survey_schema_ids_;
    std::map<std::pair<uint64_t, uint64_t>, std::pair<uint32_t, uint64_t>> survey_last_schema_;
    std::map<std::string, uint64_t> survey_scene_counts_;
};

} // namespace host::gfx
