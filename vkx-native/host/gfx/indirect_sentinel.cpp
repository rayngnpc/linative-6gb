#include "gfx/indirect_sentinel.h"

#include <algorithm>
#include <cinttypes>
#include <cstring>

#include "diag/diag.h"
#include "gfx/frame_capture.h"
#include "gfx/vk_backend.h"
#include "gfx/vk_recording.h"

namespace host::gfx {

namespace {

constexpr uint64_t kRingBytes = sizeof(IndirectSentinel::Report) * (1 + IndirectSentinel::kReports); // head + ring

const char* kind_name(IndirectSentinel::Kind k) noexcept {
    switch (k) {
    case IndirectSentinel::Kind::Dispatch:
        return "dispatch";
    case IndirectSentinel::Kind::Mesh:
        return "mesh";
    case IndirectSentinel::Kind::Draw:
        return "draw";
    case IndirectSentinel::Kind::DrawIndexed:
        return "draw_indexed";
    }
    return "unknown";
}

const char* why_name(uint32_t why) noexcept {
    if (why & IndirectSentinel::kWhyCount)
        return "count_over_max";
    if ((why & IndirectSentinel::kWhyAxis) && (why & IndirectSentinel::kWhyWork))
        return "axis_and_work_over_cap";
    if (why & IndirectSentinel::kWhyAxis)
        return "axis_over_device_limit";
    return "work_over_cap";
}

} // namespace

bool IndirectSentinel::init(VkDeviceContext& ctx, uint64_t max_groups, uint64_t max_draw) {
    shutdown();
    ctx_ = &ctx;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx.physical_device(), &props);
    for (int i = 0; i < 3; ++i)
        caps_.dispatch[i] = props.limits.maxComputeWorkGroupCount[i];
    caps_.dispatch_work = max_groups;
    caps_.mesh_work = 0;
    if (ctx.enables(VK_EXT_MESH_SHADER_EXTENSION_NAME)) {
        VkPhysicalDeviceMeshShaderPropertiesEXT mp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &mp};
        vkGetPhysicalDeviceProperties2(ctx.physical_device(), &p2);
        for (int i = 0; i < 3; ++i)
            caps_.mesh[i] = mp.maxMeshWorkGroupCount[i];
        caps_.mesh_work = std::min<uint64_t>(max_groups, mp.maxMeshWorkGroupTotalCount);
    }
    caps_.draw_work = max_draw;

    const VkDevice dev = ctx.device();
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = kRingBytes;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    ctx.gpu_memory().card().share_between_queues(bi);
    if (vkCreateBuffer(dev, &bi, nullptr, &buffer_) != VK_SUCCESS) {
        buffer_ = VK_NULL_HANDLE;
        DIAG(gpu_init_failed, "type=indirect_sentinel step=buffer");
        return false;
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(dev, buffer_, &req);
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = ctx.find_memory_type_public(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    void* map = nullptr;
    if (ai.memoryTypeIndex == UINT32_MAX ||
        ctx.gpu_memory().card().allocate(memory::MemClass::Internal, ai, &memory_) != VK_SUCCESS) {
        memory_ = VK_NULL_HANDLE;
        DIAG(gpu_init_failed, "type=indirect_sentinel step=memory");
        shutdown();
        return false;
    }
    if (vkBindBufferMemory(dev, buffer_, memory_, 0) != VK_SUCCESS ||
        vkMapMemory(dev, memory_, 0, VK_WHOLE_SIZE, 0, &map) != VK_SUCCESS) {
        DIAG(gpu_init_failed, "type=indirect_sentinel step=map");
        shutdown();
        return false;
    }
    std::memset(map, 0, size_t(kRingBytes));
    map_ = static_cast<volatile uint32_t*>(map);
    VkBufferDeviceAddressInfo bda{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    bda.buffer = buffer_;
    ring_address_ = vkGetBufferDeviceAddress(dev, &bda);
    ops_.assign(kOps, Op{});
    op_ids_.assign(kOps, 0);
    writers_.assign(kWriters, Writer{});
    writer_head_ = 0;
    next_op_ = 1;
    read_ = 0;
    enabled_.store(true, std::memory_order_release);
    return true;
}

void IndirectSentinel::shutdown() {
    enabled_.store(false, std::memory_order_release);
    if (!ctx_)
        return;
    const VkDevice dev = ctx_->device();
    if (map_ && memory_)
        vkUnmapMemory(dev, memory_);
    map_ = nullptr;
    if (buffer_)
        vkDestroyBuffer(dev, buffer_, nullptr);
    buffer_ = VK_NULL_HANDLE;
    if (memory_)
        ctx_->gpu_memory().card().free(memory_);
    memory_ = VK_NULL_HANDLE;
    ring_address_ = 0;
    ctx_ = nullptr;
}

uint32_t IndirectSentinel::note_op(Op op) {
    {
        std::lock_guard lock(writers_mu_);
        op.writers_before = writer_head_;
    }
    std::lock_guard lock(ops_mu_);
    uint32_t id = next_op_++;
    if (!id) // 0 is never an id (empty slots hold it)
        id = next_op_++;
    ops_[id & (kOps - 1)] = op;
    op_ids_[id & (kOps - 1)] = id;
    return id;
}

void IndirectSentinel::commit_writers(const std::vector<Writer>& writers) {
    if (writers.empty())
        return;
    std::lock_guard lock(writers_mu_);
    for (const Writer& w : writers)
        writers_[writer_head_++ & (kWriters - 1)] = w;
}

const char* IndirectSentinel::find_writer(const Op& op, uint64_t lo, uint64_t hi, Writer& out) const {
    std::lock_guard lock(writers_mu_);
    const uint64_t end = writer_head_;
    const uint64_t begin = end > kWriters ? end - kWriters : 0;
    // Newest first; a table view (an exact range) before a root view (a base address only).
    auto search = [&](uint64_t last, auto&& accept) {
        for (const bool want_root : {false, true})
            for (uint64_t i = last; i-- > begin;) {
                const Writer& w = writers_[i & (kWriters - 1)];
                if (w.root == want_root && w.lo < hi && lo < w.hi && accept(w)) {
                    out = w;
                    return true;
                }
            }
        return false;
    };
    if (search(end, [&](const Writer& w) { return w.rec_id == op.rec_id && w.op_idx < op.op_idx; }))
        return "same_list";
    if (search(std::min(end, op.writers_before), [&](const Writer& w) { return w.rec_id != op.rec_id; }))
        return "earlier_list";
    if (search(end, [&](const Writer& w) { return w.rec_id != op.rec_id; }))
        return "later_list";
    return "none";
}

void IndirectSentinel::drain(uint32_t queue, uint64_t vk_serial, const std::vector<Recording*>& recs,
                             FrameCapture& capture) {
    if (!enabled())
        return;
    std::lock_guard lock(drain_mu_);
    const uint32_t head = __atomic_load_n(&map_[0], __ATOMIC_ACQUIRE);
    uint64_t lost = 0;
    while (read_ != head) {
        if (head - read_ > kReports) { // the card lapped the ring: the oldest reports are gone
            lost += head - read_ - kReports;
            read_ = head - kReports;
        }
        const volatile uint32_t* src = map_ + 16 * (1 + (read_ & (kReports - 1)));
        Report r{};
        r.seq = __atomic_load_n(&src[0], __ATOMIC_ACQUIRE);
        if (r.seq != read_ + 1) {
            if (int32_t(r.seq - (read_ + 1)) > 0) { // overwritten by a later report while we read
                ++lost;
                ++read_;
                continue;
            }
            break; // reserved but not yet written: its batch is still on the card
        }
        uint32_t words[16];
        for (int i = 0; i < 16; ++i)
            words[i] = src[i];
        std::memcpy(&r, words, sizeof r);
        report(r, queue, vk_serial, recs, capture);
        ++read_;
    }
    if (__builtin_expect(lost != 0, 0))
        DIAG(gpu_indirect_sentinel_overrun, "lost=%" PRIu64 " queue=%u serial=%" PRIu64, lost, queue, vk_serial);
}

void IndirectSentinel::report(const Report& r, uint32_t queue, uint64_t vk_serial, const std::vector<Recording*>& recs,
                              FrameCapture& capture) {
    Op op{};
    bool known = false;
    {
        std::lock_guard lock(ops_mu_);
        if (op_ids_[r.op_id & (kOps - 1)] == r.op_id) {
            op = ops_[r.op_id & (kOps - 1)];
            known = true;
        }
    }
    bool in_batch = false;
    for (const Recording* rec : recs)
        in_batch |= known && rec && rec->diag_rec_id == op.rec_id;
    const bool count_word = r.record == 0xffffffffu;
    const uint64_t at = count_word ? 0 : uint64_t(r.record) * op.stride;
    const uint64_t arg_va = count_word ? op.count_guest : op.arg_guest + at;
    const uint64_t arg_dev = count_word ? op.count_device : op.arg_device + at;
    const uint64_t bytes = count_word ? 4 : std::max<uint64_t>(op.stride, 12);
    Writer w{};
    const char* where = known && arg_dev ? find_writer(op, arg_dev, arg_dev + bytes, w) : "none";
    const bool has_writer = std::strcmp(where, "none") != 0;
    const char* armed = has_writer ? capture.arm_packet_trigger(w.cs_hash ? w.cs_hash : w.pso_hash) : "no_writer";
    violations_.fetch_add(1, std::memory_order_relaxed);
    DIAG(gpu_indirect_arg_violation,
         "type=%s prog=%016" PRIx64 " pso=%016" PRIx64 " queue=%u serial=%" PRIu64
         " serial_exact=%u rec=%u op=%u record=%d why=%s arg_va=%#" PRIx64 " arg_dev=%#" PRIx64
         " words=%#x,%#x,%#x,%#x,%#x scale_x=%u max_count=%u writer=%s writer_rec=%u writer_op=%u"
         " writer_pso=%016" PRIx64 " writer_cs=%016" PRIx64 " writer_range=%#" PRIx64 "+%#" PRIx64 " writer_root=%u"
         " capture=%s known=%u",
         known ? kind_name(op.kind) : "unknown", op.stage_hash, op.pso_hash, queue, vk_serial, unsigned(in_batch),
         op.rec_id, op.op_idx, count_word ? -1 : int(r.record), why_name(r.why), arg_va, arg_dev, r.words[0],
         r.words[1], r.words[2], r.words[3], r.words[4], r.scale_x, op.max_count, where, w.rec_id, w.op_idx, w.pso_hash,
         w.cs_hash, w.lo, w.hi - w.lo, unsigned(w.root), armed, unsigned(known));
}

} // namespace host::gfx
