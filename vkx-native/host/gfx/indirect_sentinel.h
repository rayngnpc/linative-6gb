#pragma once

// The indirect-argument sentinel (DiagConfig::indirect_sentinel, GFX_INDIRECT_SENTINEL=1): a garbage group count
// written by a culling program turns its ExecuteIndirect into seconds of work and the driver resets the card, which
// destroys the evidence. With the sentinel on, every ExecuteIndirect the translator records first runs the argument
// preparation pass (indirect_args_prep.comp, which also scales dispatches for `wave_groups`) into a dense copy: each
// record the consumer will run is checked against the device's group-count limits and a cap on its work, a violating
// record is clamped to zero work, and a report goes into this ring (a count word above maxCount is reported too, and
// left to the API's own cap). When a batch retires, `drain` turns each report into
// one gpu.indirect_arg_violation event (the consumer, its queue and batch, the argument's address and words, and the
// most recent dispatch whose buffer UAVs cover that address) and arms packet capture of that writer's program
// (FrameCapture::arm_packet_trigger), so the next executions of the producer are saved as replayable packets
// (tools/triage_packet.py replays them).
//
// Off: one relaxed load per Close, nothing recorded. On: one 64-thread dispatch and two barriers per ExecuteIndirect
// (a mesh or draw one also ends and resumes its render pass), and a scan of each compute dispatch's buffer UAVs.

#include <vulkan/vulkan.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace host::gfx {

class VkDeviceContext;
class FrameCapture;
struct Recording;

class IndirectSentinel {
  public:
    enum class Kind : uint8_t { Dispatch = 1, Mesh = 2, Draw = 3, DrawIndexed = 4 };
    // A consumer, noted when it is recorded (its id goes into the prep pass's push data).
    struct Op {
        uint32_t rec_id = 0, op_idx = 0; // Recording::diag_rec_id; the breadcrumbs' operation number
        Kind kind = Kind::Dispatch;
        uint64_t pso_hash = 0, stage_hash = 0;
        uint64_t arg_guest = 0, arg_device = 0, count_guest = 0, count_device = 0;
        uint32_t stride = 0, max_count = 0;
        uint64_t writers_before = 0; // writers committed when it was recorded (lists closed before it)
    };
    // A compute dispatch's buffer UAV range (its table views, or a root UAV to the end of its backing: D3D12 gives a
    // root view no size), noted by the translator and committed at Close.
    struct Writer {
        uint64_t lo = 0, hi = 0; // device addresses, hi exclusive
        uint32_t rec_id = 0, op_idx = 0;
        uint64_t pso_hash = 0, cs_hash = 0;
        bool root = false;
    };
    // What the prep pass checks a record against.
    struct Caps {
        uint32_t dispatch[3] = {}; // maxComputeWorkGroupCount
        uint32_t mesh[3] = {};     // maxMeshWorkGroupCount (zero: no mesh shaders)
        uint64_t dispatch_work = 0, mesh_work = 0, draw_work = 0;
    };
    // One report in the ring, as indirect_args_prep.comp writes it.
    struct Report {
        uint32_t seq; // its index in the ring + 1, written last
        uint32_t op_id;
        uint32_t record; // 0xffffffff: the count word
        uint32_t why;    // kWhy* bits
        uint32_t words[5];
        uint32_t scale_x;
        uint32_t reserved[6];
    };
    static_assert(sizeof(Report) == 64);
    static constexpr uint32_t kWhyAxis = 1, kWhyWork = 2, kWhyCount = 4;
    static constexpr uint32_t kReports = 256;      // ring capacity (a power of two)
    static constexpr uint32_t kOps = 1u << 14;     // consumers remembered
    static constexpr uint32_t kWriters = 1u << 15; // writer ranges remembered

    IndirectSentinel() = default;
    IndirectSentinel(const IndirectSentinel&) = delete;
    IndirectSentinel& operator=(const IndirectSentinel&) = delete;
    ~IndirectSentinel() { shutdown(); }

    // Allocates the ring and reads the device's limits; false (and stays off) when the ring cannot be made.
    // `max_groups` caps a dispatch or mesh record's group product, `max_draw` a draw's count x instances.
    bool init(VkDeviceContext& ctx, uint64_t max_groups, uint64_t max_draw);
    void shutdown();
    bool enabled() const noexcept { return enabled_.load(std::memory_order_relaxed); }
    // Tests only: turns the checks off and on again (the ring stays).
    void set_enabled_for_test(bool on) noexcept { enabled_.store(on && map_, std::memory_order_relaxed); }

    uint64_t ring_address() const noexcept { return ring_address_; }
    uint32_t ring_mask() const noexcept { return kReports - 1; }
    const Caps& caps() const noexcept { return caps_; }

    // Notes a consumer; the id its prep pass reports under.
    uint32_t note_op(Op op);
    // A Close's writer ranges, in its operations' order.
    void commit_writers(const std::vector<Writer>& writers);
    // The reports the card finished since the last call, after the batch `vk_serial` on `queue` retired (its
    // recordings: `recs`). Emits gpu.indirect_arg_violation for each and arms capture of its writer.
    void drain(uint32_t queue, uint64_t vk_serial, const std::vector<Recording*>& recs, FrameCapture& capture);

    uint64_t violations() const noexcept { return violations_.load(std::memory_order_relaxed); }

  private:
    // The most recent writer covering [lo, hi) for `op`: one of its own list's earlier dispatches, else a list
    // closed before it was recorded, else any remembered list. The returned text names which.
    const char* find_writer(const Op& op, uint64_t lo, uint64_t hi, Writer& out) const;
    void report(const Report& r, uint32_t queue, uint64_t vk_serial, const std::vector<Recording*>& recs,
                FrameCapture& capture);

    VkDeviceContext* ctx_ = nullptr;
    std::atomic<bool> enabled_{false};
    VkBuffer buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    volatile uint32_t* map_ = nullptr;
    uint64_t ring_address_ = 0;
    Caps caps_{};

    mutable std::mutex ops_mu_;
    std::vector<Op> ops_;          // kOps, indexed by id & (kOps - 1)
    std::vector<uint32_t> op_ids_; // the id each slot holds
    uint32_t next_op_ = 1;

    mutable std::mutex writers_mu_;
    std::vector<Writer> writers_; // kWriters, a ring
    uint64_t writer_head_ = 0;    // writers committed so far

    std::mutex drain_mu_;
    uint32_t read_ = 0; // the next report to read
    std::atomic<uint64_t> violations_{0};
};

} // namespace host::gfx
