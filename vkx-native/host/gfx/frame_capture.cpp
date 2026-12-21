#include "gfx/frame_capture.h"
#include "diag/diag.h"
#include "gfx/frame_capture_internal.h"

#include "gfx/desc/pipeline_desc.h"
#include "gfx/gfx_auditor.h"
#include "gfx/root_binding.h"
#include "gfx/translate.h"
#include "gfx/vk_backend.h"
#include "os/vm.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>

namespace host::gfx {

namespace {
std::atomic<bool> g_frame_capture_claimed{false};
} // namespace

namespace frame_capture_detail {

bool ensure_dir(const std::string& dir) {
    if (dir.empty())
        return false;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    return std::filesystem::is_directory(dir, ec);
}

bool is_integer_format(VkFormat fmt) noexcept {
    switch (fmt) {
    case VK_FORMAT_R8_UINT:
    case VK_FORMAT_R8G8_UINT:
    case VK_FORMAT_R8G8B8A8_UINT:
    case VK_FORMAT_R16_UINT:
    case VK_FORMAT_R16G16_UINT:
    case VK_FORMAT_R16G16B16A16_UINT:
    case VK_FORMAT_A2B10G10R10_UINT_PACK32:
    case VK_FORMAT_R32_UINT:
    case VK_FORMAT_R32_SINT:
    case VK_FORMAT_R32G32_UINT:
    case VK_FORMAT_R32G32B32A32_UINT:
        return true;
    default:
        return false;
    }
}

const char* survey_kind_name(SurveyOpKind k) noexcept {
    switch (k) {
    case SurveyOpKind::Draw:
        return "DRAW";
    case SurveyOpKind::DrawIndirect:
        return "DRAW_INDIRECT";
    case SurveyOpKind::MeshDirect:
        return "MESH_DIRECT";
    case SurveyOpKind::MeshIndirect:
        return "MESH_INDIRECT";
    case SurveyOpKind::Dispatch:
        return "DISPATCH";
    case SurveyOpKind::DispatchIndirect:
        return "DISPATCH_INDIRECT";
    }
    return "UNKNOWN";
}

// GFX10.3 image format numeric class (matches translator/src/emit.h): 0=float/unorm/snorm/srgb/bc, 1=sint, 2=uint.
uint8_t gfx10_tsharp_class(uint32_t fmt) noexcept {
    static constexpr uint64_t kUintMask[5] = {0x5041020408140820ull, 0x920ull, 0x2234000ull, 0ull, 0x415555400ull};
    static constexpr uint64_t kSintMask[5] = {0xa082040810281040ull, 0x1240ull, 0ull, 0ull, 0x800000000ull};
    const uint32_t b = (fmt & 0x1ffu) >> 6u;
    const uint32_t k = fmt & 63u;
    if (b < 5u) {
        if ((kUintMask[b] >> k) & 1u)
            return 2u;
        if ((kSintMask[b] >> k) & 1u)
            return 1u;
    }
    return 0u;
}

uint64_t fnv1a64_mix(uint64_t h, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
        h ^= (v >> (i * 8)) & 0xffu;
        h *= 1099511628211ull;
    }
    return h;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(char(c));
        } else if (c == '\n') {
            out += "\\n";
        } else if (c == '\r') {
            out += "\\r";
        } else if (c == '\t') {
            out += "\\t";
        } else if (c < 0x20u) {
            char b[8];
            std::snprintf(b, sizeof b, "\\u%04x", unsigned(c));
            out += b;
        } else {
            out.push_back(char(c));
        }
    }
    return out;
}

bool write_binary_file(const std::string& path, const void* data, size_t bytes) {
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f)
        return false;
    const bool ok = (bytes == 0 || std::fwrite(data, 1, bytes, f) == bytes) && std::fclose(f) == 0;
    if (!ok) {
        std::remove(tmp.c_str());
        return false;
    }
    return std::rename(tmp.c_str(), path.c_str()) == 0;
}

void emit_barrier(VkCommandBuffer cmd, VkPipelineStageFlags2 ss, VkAccessFlags2 sa, VkPipelineStageFlags2 ds,
                  VkAccessFlags2 da) {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = ss;
    mb.srcAccessMask = sa;
    mb.dstStageMask = ds;
    mb.dstAccessMask = da;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &dep);
}

bool read_memory(uint64_t va, void* out, size_t n) noexcept {
    return va >= 0x10000 && n && os::read_memory(va, out, n);
}

// `buffers`: after each table slot that holds a buffer descriptor (its fourth word's type field is 0), the first
// bytes at the address it names.
std::string format_focus_inputs(const RootBinder* binder, bool compute, bool buffers,
                                std::vector<FrameCaptureOp::BufferDump>* whole, FrameCapture* views,
                                FrameCaptureOp* draw) {
    if (!binder)
        return {};
    const RootLayout* layout = binder->layout(compute);
    if (!layout)
        return {};
    std::string out;
    char buf[256];
    const HeapBinding& rh = binder->resource_heap();
    std::snprintf(buf, sizeof buf, "resource_heap game_va=0x%llx final_va=0x%llx bytes=0x%llx params=%zu\n",
                  static_cast<unsigned long long>(rh.game_va), static_cast<unsigned long long>(rh.final_va),
                  static_cast<unsigned long long>(rh.bytes), layout->parameters.size());
    out += buf;
    for (size_t i = 0; i < layout->parameters.size() && i < RootValues::kMaxParameters; ++i) {
        const auto& p = layout->parameters[i];
        const uint64_t val = binder->view_value(compute, uint32_t(i)) & RootValues::kValueMask;
        std::snprintf(buf, sizeof buf, "param[%zu] type=%u val=0x%llx", i, p.parameter_type,
                      static_cast<unsigned long long>(val));
        out += buf;
        if (p.parameter_type == 1) { // root constants
            const uint32_t n = std::min<uint32_t>(p.constants.num_32bit_values, kMaxRootConstants);
            const uint32_t* d = binder->constants_data(compute, uint32_t(i));
            out += " consts=[";
            for (uint32_t k = 0; k < n; ++k) {
                std::snprintf(buf, sizeof buf, k ? " 0x%08x" : "0x%08x", d ? d[k] : 0u);
                out += buf;
            }
            out += "]";
        }
        out += "\n";
        if (views && views->config().row_step && !compute) {
            // Keep the material's small constant tables with a source snapshot, never the large global heap.
            if (!views->config().index_sources || p.parameter_type != 0 || table_slots(p) > 8)
                continue;
            whole = nullptr; // The bounded 1 KiB payload below is sufficient for a constant table.
        }
        if (p.parameter_type == 0 && val >= rh.game_va && val < rh.game_va + rh.bytes) {
            const uint64_t avail = (rh.game_va + rh.bytes - val) / 32u;
            const uint64_t n = std::min<uint64_t>(std::min<uint64_t>(avail, 192u), table_slots(p));
            for (uint64_t s = 0; s < n; ++s) {
                uint32_t w[8] = {};
                const uint64_t read_va = reinterpret_cast<uintptr_t>(
                    memory::descriptor_read_ptr(reinterpret_cast<const void*>(val + s * 32u), 32));
                if (!read_memory(read_va, w, 32))
                    continue;
                if ((w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7]) == 0)
                    continue;
                std::snprintf(buf, sizeof buf, "  table[%zu][%llu] = %08x %08x %08x %08x  %08x %08x %08x %08x\n", i,
                              static_cast<unsigned long long>(s), w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
                out += buf;
                if (views)
                    out += views->describe_image_descriptor(w);
                if (buffers && (w[3] >> 30) == 0 && w[3]) {
                    const uint64_t final = uint64_t(w[0]) | uint64_t(w[1] & 0xffffu) << 32;
                    const uint64_t game = views ? views->game_address_of(final) : 0;
                    const uint64_t at = game ? game : final;
                    const uint32_t stride = (w[1] >> 16) & 0x3fffu;
                    const uint64_t want = std::min<uint64_t>(uint64_t(w[2]) * std::max(stride, 1u), 1024u);
                    uint8_t bytes[1024];
                    std::snprintf(buf, sizeof buf, "    buffer at final 0x%llx game 0x%llx stride %u records %u:",
                                  static_cast<unsigned long long>(final), static_cast<unsigned long long>(game), stride,
                                  w[2]);
                    out += buf;
                    auto read = [&](uint8_t* dst, size_t size) {
                        return game ? views->read_guest_bytes(game, dst, size) : read_memory(final, dst, size);
                    };
                    if (!want || !read(bytes, size_t(want))) {
                        out += " not readable here\n";
                        continue;
                    }
                    if (const uint64_t all = uint64_t(w[2]) * std::max(stride, 1u); whole && all <= (1u << 20)) {
                        FrameCaptureOp::BufferDump d;
                        d.slot = uint32_t(i * 1000 + s);
                        d.address = at;
                        d.bytes.resize(size_t(all));
                        if (read(d.bytes.data(), d.bytes.size()))
                            whole->push_back(std::move(d));
                    }
                    for (uint64_t b = 0; b < want; b += 4) {
                        uint32_t word = 0;
                        std::memcpy(&word, bytes + b, std::min<uint64_t>(4, want - b));
                        if (b % 32 == 0) {
                            std::snprintf(buf, sizeof buf, "\n      +%03llx", static_cast<unsigned long long>(b));
                            out += buf;
                        }
                        std::snprintf(buf, sizeof buf, " %08x", word);
                        out += buf;
                    }
                    out += "\n";
                }
            }
        }
    }
    // The configured index lookup: heap indices read from a raw buffer, each resolved to the texture it names.
    if (views && views->config().index_count) {
        const FrameCaptureConfig& c = views->config();
        const uint64_t tval = c.index_table < layout->parameters.size()
                                  ? binder->view_value(compute, c.index_table) & RootValues::kValueMask
                                  : 0;
        uint32_t w[8] = {};
        uint64_t off = 0;
        if (c.index_param >= 0) {
            const size_t i = size_t(c.index_param);
            if (i >= layout->parameters.size() || layout->parameters[i].parameter_type != 1 ||
                c.index_const >= std::min(layout->parameters[i].constants.num_32bit_values, kMaxRootConstants))
                return out + "index lookup: no configured root constant on this draw\n";
            const uint32_t* d = binder->constants_data(compute, uint32_t(i));
            if (!d)
                return out + "index lookup: root constants unavailable\n";
            off = d[c.index_const];
        }
        const uint64_t idx_slot_va = tval ? reinterpret_cast<uintptr_t>(memory::descriptor_read_ptr(
                                                reinterpret_cast<const void*>(tval + uint64_t(c.index_slot) * 32u), 32))
                                          : 0;
        if (!tval || !read_memory(idx_slot_va, w, 32) || (w[3] >> 30) != 0) {
            out += "index lookup: no raw buffer at the configured table slot\n";
        } else {
            const uint64_t final = uint64_t(w[0]) | uint64_t(w[1] & 0xffffu) << 32;
            const uint64_t game = views->game_address_of(final);
            const uint32_t n = std::min<uint32_t>(c.index_count, 64);
            uint32_t idx[64] = {};
            std::snprintf(buf, sizeof buf, "index lookup table[%u][%u] +0x%llx x%u:\n", c.index_table, c.index_slot,
                          static_cast<unsigned long long>(off), n);
            out += buf;
            const size_t bytes = size_t(n) * sizeof(*idx);
            if (!(game ? views->read_guest_bytes(game + off, reinterpret_cast<uint8_t*>(idx), bytes)
                       : read_memory(final + off, idx, bytes))) {
                out += "  not readable here\n";
            } else {
                for (uint32_t k = 0; k < n; ++k) {
                    std::snprintf(buf, sizeof buf, "  index[%u] = 0x%x\n", k, idx[k]);
                    out += buf;
                    uint32_t t[8] = {};
                    const uint64_t t_va = reinterpret_cast<uintptr_t>(memory::descriptor_read_ptr(
                        reinterpret_cast<const void*>(rh.game_va + uint64_t(idx[k]) * 32u), 32));
                    if (uint64_t(idx[k]) * 32u + 32u <= rh.bytes && read_memory(t_va, t, 32)) {
                        out += views->describe_image_descriptor(t);
                        if (draw && (c.index_sources & (uint64_t{1} << k)))
                            views->note_index_source(*draw, t);
                    }
                }
            }
        }
    }
    return out;
}

} // namespace frame_capture_detail

using namespace frame_capture_detail;

void FrameCapture::parse_frame_spec(const std::string& spec) {
    ranges_.clear();
    busy_ranges_.clear();
    all_frames_ = false;
    time_s_ = -1.0;
    time_frame_.store(UINT64_MAX, std::memory_order_relaxed);
    if (spec == "all" || spec == "*") {
        all_frames_ = true;
        return;
    }
    const char* p = spec.c_str();
    while (*p) {
        while (*p == ',' || *p == ' ' || *p == '\t')
            ++p;
        if (!*p)
            break;
        if (std::strncmp(p, "t+", 2) == 0) { // the first frame presented that many seconds after the start
            char* tend = nullptr;
            time_s_ = std::strtod(p + 2, &tend);
            if (tend == p + 2)
                break;
            p = tend;
            continue;
        }
        const bool from_busy = std::strncmp(p, "busy+", 5) == 0;
        if (from_busy)
            p += 5;
        char* end = nullptr;
        const uint64_t a = std::strtoull(p, &end, 10);
        uint64_t b = a;
        if (end && *end == '-') {
            char* end2 = nullptr;
            b = std::strtoull(end + 1, &end2, 10);
            end = end2;
        }
        if (end == p)
            break;
        (from_busy ? busy_ranges_ : ranges_).emplace_back(a, std::max(a, b));
        p = end;
    }
}

std::string FrameCapture::describe_image_descriptor(const uint32_t w[8]) const {
    // An image descriptor carries its upper four words; a buffer's are zero or native-tagged (native_binding_abi.h).
    if (!ctx_ || !native_abi::slot_is_image(w))
        return {};
    const DescriptorHeapStore& heaps = ctx_->descriptor_heaps();
    const uint32_t index = w[0] & (DescriptorHeapStore::kMaxImageIndex - 1);
    if (__builtin_expect(index == 0u && GfxAuditor::audit_textures_enabled(), 0))
        GfxAuditor::instance().on_null_tsharp_bind(0, 0u, false, "frame_capture_tsharp_idx0");
    char buf[512];
    // Read under the heap's lock: the game's table is read as it stands, and the view at an index may be released
    // and freed by the completion thread this instant. While the index is held the view and its image are objects.
    bool owned = false;
    heaps.with_owner(index, [&](void* o) {
        const auto* v = static_cast<const ImageView*>(o);
        if (!v || !v->image)
            return;
        owned = true;
        const Image* img = v->image;
        std::snprintf(
            buf, sizeof buf,
            "    image heap=0x%x replaced=%d img=#%llu va=0x%llx bytes=0x%llx dim=%ux%ux%u mips=%u first_mip=%u "
            "layout_off=0x%llx img_dxgi=%u img_vk=%d view_vk=%d view_mips=%u+%u view_layers=%u+%u "
            "swizzle=%u,%u,%u,%u stale=%d\n",
            index, int(heaps.replaced(index)), static_cast<unsigned long long>(img->image_id),
            static_cast<unsigned long long>(img->guest_va), static_cast<unsigned long long>(img->guest_bytes),
            img->width, img->height, img->layers, img->mips, img->first_mip,
            static_cast<unsigned long long>(img->guest_layout_offset), img->dxgi_format, int(img->format),
            int(v->key.format), v->key.base_mip, v->key.mip_count, v->key.base_layer, v->key.layer_count,
            v->key.swizzle[0], v->key.swizzle[1], v->key.swizzle[2], v->key.swizzle[3],
            int(img->stale.load(std::memory_order_relaxed)));
    });
    if (!owned)
        std::snprintf(buf, sizeof buf, "    image heap=0x%x replaced=%d owner=none\n", index,
                      int(heaps.replaced(index)));
    return buf;
}

bool FrameCapture::is_target_frame(uint64_t frame, uint64_t busy_base) const noexcept {
    if (all_frames_)
        return true;
    // The time's choice is three frames: lists are translated as the game hands them over, ahead of the present
    // that ends their frame, and one frame's window has come back empty (run 327).
    if (const uint64_t t = time_frame_.load(std::memory_order_relaxed); t != UINT64_MAX && frame >= t && frame < t + 3)
        return true;
    for (const auto& [a, b] : ranges_)
        if (frame >= a && frame <= b)
            return true;
    if (busy_base != UINT64_MAX && frame >= busy_base)
        for (const auto& [a, b] : busy_ranges_)
            if (frame - busy_base >= a && frame - busy_base <= b)
                return true;
    return false;
}

bool FrameCapture::matches_focus(const PipelineProfileInfo& pi) const noexcept {
    if (!cfg_.has_focus_shader())
        return false;
    return cfg_.matches_focus_hash(pi.pso_hash) || cfg_.matches_focus_hash(pi.stage_hash[0]) ||
           cfg_.matches_focus_hash(pi.stage_hash[1]) || cfg_.matches_focus_hash(pi.stage_hash[2]);
}

bool FrameCapture::matches_packet_target(const PipelineProfileInfo& pi) const noexcept {
    if (!cfg_.dispatch_packet)
        return false;
    if (cfg_.packet_trigger)
        return trigger_live_.load(std::memory_order_relaxed) &&
               triggered(pi.stage_hash[0] ? pi.stage_hash[0] : pi.pso_hash);
    return !cfg_.has_focus_shader() || matches_focus(pi);
}

bool FrameCapture::triggered(uint64_t key) const {
    std::lock_guard<std::mutex> lock(packet_budget_mutex_);
    const auto it = trigger_left_.find(key);
    return it != trigger_left_.end() && it->second > 0;
}

const char* FrameCapture::arm_packet_trigger(uint64_t program) {
    if (!enabled_.load(std::memory_order_acquire) || !cfg_.packet_trigger || !program)
        return "off";
    std::lock_guard<std::mutex> lock(packet_budget_mutex_);
    if (packets_taken_by_shader_[program] >= cfg_.packet_max_dispatches)
        return "budget";
    uint32_t& left = trigger_left_[program];
    left =
        std::max(left, std::min(cfg_.packet_trigger, cfg_.packet_max_dispatches - packets_taken_by_shader_[program]));
    trigger_live_.store(true, std::memory_order_release);
    return "armed";
}

bool FrameCapture::claim_packet_slot(uint64_t key) {
    if (cfg_.packet_trigger) {
        std::lock_guard<std::mutex> lock(packet_budget_mutex_);
        const auto it = trigger_left_.find(key);
        if (it == trigger_left_.end() || !it->second || packets_taken_by_shader_[key] >= cfg_.packet_max_dispatches)
            return false;
        ++packets_taken_by_shader_[key];
        if (!--it->second)
            trigger_left_.erase(it);
        trigger_live_.store(!trigger_left_.empty(), std::memory_order_release);
        return true;
    }
    if (cfg_.focus_shaders.size() > 1) {
        std::lock_guard<std::mutex> lock(packet_budget_mutex_);
        uint32_t& count = packets_taken_by_shader_[key];
        if (count >= cfg_.packet_max_dispatches)
            return false;
        ++count;
        return true;
    }
    if (packets_taken_.load(std::memory_order_relaxed) >= cfg_.packet_max_dispatches)
        return false;
    if (packets_taken_.fetch_add(1, std::memory_order_relaxed) < cfg_.packet_max_dispatches)
        return true;
    packets_taken_.fetch_sub(1, std::memory_order_relaxed);
    return false;
}

void FrameCapture::release_packet_slot(uint64_t key) {
    if (cfg_.packet_trigger) {
        std::lock_guard<std::mutex> lock(packet_budget_mutex_);
        if (auto it = packets_taken_by_shader_.find(key); it != packets_taken_by_shader_.end() && it->second > 0)
            --it->second;
        ++trigger_left_[key];
        trigger_live_.store(true, std::memory_order_release);
        return;
    }
    if (cfg_.focus_shaders.size() > 1) {
        std::lock_guard<std::mutex> lock(packet_budget_mutex_);
        if (auto it = packets_taken_by_shader_.find(key); it != packets_taken_by_shader_.end() && it->second > 0)
            --it->second;
        return;
    }
    packets_taken_.fetch_sub(1, std::memory_order_relaxed);
}

void FrameCapture::set_active_scene(const std::string& label, uint64_t present_frame, uint64_t busy_base,
                                    bool reached) {
    std::lock_guard<std::mutex> lock(scene_mutex_);
    active_scene_ = label.empty() ? "default" : label;
    active_scene_frame_ = present_frame;
    active_scene_busy_base_ = busy_base;
    active_scene_reached_ = reached;
}

std::string FrameCapture::active_scene() const {
    std::lock_guard<std::mutex> lock(scene_mutex_);
    return active_scene_;
}

bool FrameCapture::open_outputs(const FrameCaptureConfig& cfg) {
    if (!ensure_dir(cfg.dir)) {
        char q[256];
        DIAG(gfx_capture_config, "why=mkdir_failed path=%s", diag::quote(q, sizeof q, cfg.dir.c_str()));
        return false;
    }
    const std::string passes_path = cfg.dir + "/passes.tsv";
    const std::string targets_path = cfg.dir + (cfg.row_step ? "/rows.tsv" : "/targets.tsv");
    FILE* pf = std::fopen(passes_path.c_str(), "w");
    FILE* tf = std::fopen(targets_path.c_str(), "w");
    if (!pf || !tf) {
        if (pf)
            std::fclose(pf);
        if (tf)
            std::fclose(tf);
        char q[256];
        DIAG(gfx_capture_config, "why=open_tsv_failed path=%s", diag::quote(q, sizeof q, cfg.dir.c_str()));
        return false;
    }
    std::fprintf(pf, "seq\tframe\tqueue\tvk_serial\tkind\tdraws\tpso_hash\tstage0_hash\tstage1_hash\tstage2_hash\t"
                     "extra_ps\tdim0\tdim1\tdim2\twg0\twg1\twg2\text_w\text_h\trtv_cnt\thas_dsv\tslices\tsrvs\t"
                     "pipe_mode\toverride_active\tdirect_override_fallbacks\tbatched_disabled\t"
                     "barriers_forced_conservative\n");
    std::fflush(pf);
    if (cfg.row_step)
        std::fprintf(tf, "seq\tslot\timg_id\tvk_fmt\tw\th\trow_step\traw\n");
    else
        std::fprintf(
            tf,
            "seq\tframe\tqueue\tvk_serial\tkind\trole\tslot\timg_id\tguest_va\tdxgi_fmt\tvk_fmt\t"
            "w\th\tmip\tlayer\tpso_hash\tstage0_hash\tstage1_hash\t"
            "min_r\tmin_g\tmin_b\tmax_r\tmax_g\tmax_b\tmean_r\tmean_g\tmean_b\t"
            "nan_cnt\tinf_cnt\tneg_cnt\tgt10\tgt100\tgt1000\tblue_spike\t"
            "peak_x\tpeak_y\tpeak_r\tpeak_g\tpeak_b\tpeak_a\tppm\traw\tpatch_x\tpatch_y\tview_vk_fmt\tview_swizzle\n");
    std::fflush(tf);
    passes_file_ = pf;
    targets_file_ = tf;
    if (cfg.survey) {
        survey_events_file_ = std::fopen((cfg.dir + "/survey_events.tsv").c_str(), "w");
        survey_schemas_file_ = std::fopen((cfg.dir + "/survey_schemas.tsv").c_str(), "w");
        survey_transitions_file_ = std::fopen((cfg.dir + "/survey_transitions.tsv").c_str(), "w");
        if (!survey_events_file_ || !survey_schemas_file_ || !survey_transitions_file_) {
            if (survey_events_file_)
                std::fclose(survey_events_file_);
            if (survey_schemas_file_)
                std::fclose(survey_schemas_file_);
            if (survey_transitions_file_)
                std::fclose(survey_transitions_file_);
            survey_events_file_ = survey_schemas_file_ = survey_transitions_file_ = nullptr;
            std::fclose(passes_file_);
            std::fclose(targets_file_);
            passes_file_ = targets_file_ = nullptr;
            return false;
        }
        const char* ev_hdr = "seq\tframe\tqueue\tvk_serial\tlist_op\tkind\tscene\tpso_hash\tstage0_hash\tstage1_hash\t"
                             "stage2_hash\troot_key\troot_flags\tdim0\tdim1\tdim2\twg0\twg1\twg2\tschema_id\t"
                             "complete\tunknown_flags\ttable_va\n";
        const char* sc_hdr = "schema_id\troot_key\troot_flags\tslot_count\tslots\n";
        const char* tr_hdr = "seq\tframe\tscene\tpso_hash\tstage0_hash\ttable_va\tprev_schema\tnext_schema\t"
                             "same_table_va\n";
        std::fputs(ev_hdr, survey_events_file_);
        std::fputs(sc_hdr, survey_schemas_file_);
        std::fputs(tr_hdr, survey_transitions_file_);
        std::fflush(survey_events_file_);
        std::fflush(survey_schemas_file_);
        std::fflush(survey_transitions_file_);
        survey_seq_ = 0;
        survey_serialized_bytes_ = std::strlen(ev_hdr) + std::strlen(sc_hdr) + std::strlen(tr_hdr);
        survey_total_events_ = 0;
        survey_complete_events_ = 0;
        survey_incomplete_events_ = 0;
        survey_truncated_events_ = 0;
        survey_transitions_count_ = 0;
        survey_same_addr_mutations_ = 0;
        survey_truncated_ = false;
        survey_schema_ids_.clear();
        survey_last_schema_.clear();
        survey_scene_counts_.clear();
        write_survey_summary_locked();
    }
    return true;
}

void FrameCapture::init(VkDeviceContext* ctx) {
    const FrameCaptureConfig& cfg = ctx->config().capture;
    if (cfg.dir.empty())
        return;
    if (g_frame_capture_claimed.exchange(true, std::memory_order_acq_rel))
        return;
    claimed_global_ = true;
    if (!configure(ctx, cfg)) {
        claimed_global_ = false;
        g_frame_capture_claimed.store(false, std::memory_order_release);
    }
}

bool FrameCapture::configure(VkDeviceContext* ctx, const FrameCaptureConfig& cfg) {
    shutdown();
    ctx_ = ctx;
    cfg_ = cfg;
    if (!cfg.cull_draws.empty() && !cfg.focus_shader) {
        DIAG(gfx_capture_config, "why=cull_draws_needs_shader");
        return false;
    }
    if (cfg.index_sources && (!cfg.row_step || !cfg.focus_shader || !cfg.index_count)) {
        DIAG(gfx_capture_config, "why=index_sources_needs_rows_shader_lookup");
        return false;
    }
    if (cfg.refs.mib && (cfg.cull_draws.empty() || !cfg.refs.mask || !cfg.refs.stride || cfg.refs.stride % 4 ||
                         cfg.refs.table >= RootValues::kMaxParameters || cfg.refs.param >= RootValues::kMaxParameters ||
                         cfg.refs.word >= kMaxRootConstants || cfg.refs.mib > 1024 || !init_cull_refs())) {
        DIAG(gfx_capture_config, "why=invalid_cull_refs");
        return false;
    }
    source_images_.clear();
    {
        std::lock_guard lock(heap_trace_mutex_);
        heap_trace_history_.clear();
    }
    if (cfg.row_step)
        DIAG_ALWAYS(gfx_capture_status, "phase=rtv_rows slot=%u w=%u h=%u step=%u", cfg.rows_slot, cfg.rows_w,
                    cfg.rows_h, cfg.row_step);
    parse_frame_spec(cfg.frame_spec);
    if (!open_outputs(cfg))
        return false;
    in_flight_bytes_.store(0, std::memory_order_relaxed);
    slices_taken_.store(0, std::memory_order_relaxed);
    raw_dumps_written_.store(0, std::memory_order_relaxed);
    seq_.store(0, std::memory_order_relaxed);
    packets_taken_.store(0, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(packet_budget_mutex_);
        packets_taken_by_shader_.clear();
        trigger_left_.clear();
        trigger_live_.store(false, std::memory_order_relaxed);
    }
    current_frame_.store(0, std::memory_order_relaxed);
    const bool track_views = cfg_.has_focus_shader() || cfg_.watch_draws || cfg_.row_step != 0 ||
                             cfg_.index_count != 0 || !cfg_.cull_draws.empty() || cfg_.refs.mib != 0 ||
                             cfg_.dispatch_packet || cfg_.packet_trigger != 0;
    tracks_buffer_views_.store(track_views, std::memory_order_release);
    enabled_.store(true, std::memory_order_release);
    armed_.store(is_target_frame(0, UINT64_MAX), std::memory_order_release);
    char qd[256], qf[128];
    DIAG_ALWAYS(gfx_capture_status,
                "phase=armed dir=%s frames=%s min_dim=%u max_mb=%llu max_slices=%u raw=%u focus=%016llx survey=%u "
                "packet=%u",
                diag::quote(qd, sizeof qd, cfg_.dir.c_str()), diag::quote(qf, sizeof qf, cfg_.frame_spec.c_str()),
                cfg_.min_dim, static_cast<unsigned long long>(cfg_.max_staging_bytes / (1024ull * 1024ull)),
                cfg_.max_slices, cfg_.raw_mode, static_cast<unsigned long long>(cfg_.focus_shader),
                unsigned(cfg_.survey), unsigned(cfg_.dispatch_packet));
    return true;
}

void FrameCapture::shutdown() {
    armed_.store(false, std::memory_order_release);
    tracks_buffer_views_.store(false, std::memory_order_release);
    enabled_.store(false, std::memory_order_release);
    std::lock_guard<std::mutex> lock(io_mutex_);
    zero_work_packets_.clear();
    compute_programs_.clear();
    if (refs_pipeline_) {
        vkDestroyPipeline(ctx_->device(), refs_pipeline_, nullptr);
        refs_pipeline_ = VK_NULL_HANDLE;
    }
    if (survey_events_file_ || survey_schemas_file_ || survey_transitions_file_) {
        write_survey_summary_locked();
    }
    if (survey_events_file_) {
        std::fflush(survey_events_file_);
        std::fclose(survey_events_file_);
        survey_events_file_ = nullptr;
    }
    if (survey_schemas_file_) {
        std::fflush(survey_schemas_file_);
        std::fclose(survey_schemas_file_);
        survey_schemas_file_ = nullptr;
    }
    if (survey_transitions_file_) {
        std::fflush(survey_transitions_file_);
        std::fclose(survey_transitions_file_);
        survey_transitions_file_ = nullptr;
    }
    if (passes_file_) {
        std::fflush(passes_file_);
        std::fclose(passes_file_);
        passes_file_ = nullptr;
    }
    if (targets_file_) {
        std::fflush(targets_file_);
        std::fclose(targets_file_);
        targets_file_ = nullptr;
    }
    if (bursts_file_) {
        std::fflush(bursts_file_);
        std::fclose(bursts_file_);
        bursts_file_ = nullptr;
    }
    burst_seq_ = 0;
    if (claimed_global_) {
        claimed_global_ = false;
        g_frame_capture_claimed.store(false, std::memory_order_release);
    }
}

void FrameCapture::arm_next_frames(uint32_t count, uint32_t backbuffer_frames, bool conservative_barriers) noexcept {
    if (!enabled_.load(std::memory_order_acquire) || count == 0)
        return;
    slices_taken_.store(0, std::memory_order_relaxed);
    raw_dumps_written_.store(0, std::memory_order_relaxed);
    if (!cfg_.packet_trigger) {
        packets_taken_.store(0, std::memory_order_relaxed);
        std::lock_guard<std::mutex> plock(packet_budget_mutex_);
        packets_taken_by_shader_.clear();
    }
    hotkey_frames_remaining_.store(count, std::memory_order_release);
    const uint64_t trigger_frame = last_present_frame_.load(std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(io_mutex_);
    if (!bursts_file_ && !cfg_.dir.empty()) {
        bursts_file_ = std::fopen((cfg_.dir + "/bursts.tsv").c_str(), "w");
        if (bursts_file_) {
            std::fputs("burst_id\ttrigger_frame\tpass_frames\tbackbuffer_frames\tconservative_barriers\t"
                       "include_uint\tmax_slices\tdispatch_packet\tpacket_max\t"
                       "mirror_generic_allowed\tbatched_disabled\tbarriers_forced_conservative\n",
                       bursts_file_);
        }
    }
    if (bursts_file_) {
        const uint32_t bid = ++burst_seq_;
        const bool mirror_generic_allowed =
            !cfg_.dispatch_packet && cfg_.cull_draws.empty() && !cfg_.index_sources && cfg_.refs.mib == 0;
        const bool batched_disabled = ctx_ && ctx_->instance_compute_runs_enabled();
        const bool barriers_forced_conservative = true;
        std::fprintf(bursts_file_, "%u\t%llu\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%u\n", bid,
                     static_cast<unsigned long long>(trigger_frame), count, backbuffer_frames,
                     unsigned(conservative_barriers), unsigned(cfg_.include_uint), cfg_.max_slices,
                     unsigned(cfg_.dispatch_packet), cfg_.packet_max_dispatches, unsigned(mirror_generic_allowed),
                     unsigned(batched_disabled), unsigned(barriers_forced_conservative));
        std::fflush(bursts_file_);
    }
}

void FrameCapture::on_present(uint64_t next_frame, uint64_t busy_base) noexcept {
    last_present_frame_.store(next_frame, std::memory_order_relaxed);
    last_busy_base_.store(busy_base, std::memory_order_relaxed);
    if (!enabled_.load(std::memory_order_relaxed))
        return;
    current_frame_.store(next_frame, std::memory_order_relaxed);
    if (time_s_ >= 0.0 && time_frame_.load(std::memory_order_relaxed) == UINT64_MAX &&
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count() >= time_s_) {
        time_frame_.store(next_frame, std::memory_order_relaxed);
        DIAG_ALWAYS(gfx_capture_status, "phase=time_trigger time_s=%.1f start_frame=%llu", time_s_,
                    static_cast<unsigned long long>(next_frame));
    }
    bool arm_hotkey = false;
    uint32_t rem = hotkey_frames_remaining_.load(std::memory_order_acquire);
    while (rem > 0) {
        if (hotkey_frames_remaining_.compare_exchange_weak(rem, rem - 1u, std::memory_order_acq_rel)) {
            arm_hotkey = true;
            break;
        }
    }
    if (arm_hotkey) {
        slices_taken_.store(0, std::memory_order_relaxed);
        raw_dumps_written_.store(0, std::memory_order_relaxed);
    }
    armed_.store(arm_hotkey || is_target_frame(next_frame, busy_base), std::memory_order_release);
}

bool FrameCapture::allocate_slice(FrameCaptureSlice& s, uint64_t bytes, VkBufferUsageFlags usage) {
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | usage;
    if (vkCreateBuffer(ctx_->device(), &bci, nullptr, &s.buffer) != VK_SUCCESS) {
        s.skipped_budget = true;
        return false;
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx_->device(), s.buffer, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)
        ai.pNext = &flags;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = ctx_->find_memory_type_public(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                                                               VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX)
        ai.memoryTypeIndex = ctx_->find_memory_type_public(
            req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX ||
        ctx_->gpu_memory().card().allocate(memory::MemClass::Internal, ai, &s.memory) != VK_SUCCESS) {
        vkDestroyBuffer(ctx_->device(), s.buffer, nullptr);
        s.buffer = VK_NULL_HANDLE;
        s.skipped_budget = true;
        return false;
    }
    if (vkBindBufferMemory(ctx_->device(), s.buffer, s.memory, 0) != VK_SUCCESS ||
        vkMapMemory(ctx_->device(), s.memory, 0, bytes, 0, &s.map) != VK_SUCCESS) {
        vkDestroyBuffer(ctx_->device(), s.buffer, nullptr);
        ctx_->gpu_memory().card().free(s.memory);
        s.buffer = VK_NULL_HANDLE;
        s.memory = VK_NULL_HANDLE;
        s.map = nullptr;
        s.skipped_budget = true;
        return false;
    }
    s.bytes = bytes;
    in_flight_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    return true;
}

bool FrameCapture::allocate_bounded_slice(FrameCaptureSlice& s, uint64_t bytes, VkBufferUsageFlags usage,
                                          uint64_t max_bytes) {
    std::lock_guard lock(budget_mutex_);
    const uint64_t cap = max_bytes ? std::min(max_bytes, cfg_.max_staging_bytes) : cfg_.max_staging_bytes;
    if (!bytes || bytes > cap || in_flight_bytes_.load(std::memory_order_relaxed) > cap - bytes) {
        s.skipped_budget = true;
        return false;
    }
    return allocate_slice(s, bytes, usage);
}

void FrameCapture::free_slice(FrameCaptureSlice& s) {
    if (!ctx_)
        return;
    if (s.map && s.memory != VK_NULL_HANDLE)
        vkUnmapMemory(ctx_->device(), s.memory);
    if (s.buffer != VK_NULL_HANDLE)
        vkDestroyBuffer(ctx_->device(), s.buffer, nullptr);
    if (s.memory != VK_NULL_HANDLE)
        ctx_->gpu_memory().card().free(s.memory);
    if (s.bytes)
        in_flight_bytes_.fetch_sub(s.bytes, std::memory_order_relaxed);
    s.map = nullptr;
    s.buffer = VK_NULL_HANDLE;
    s.memory = VK_NULL_HANDLE;
    s.bytes = 0;
}

void FrameCapture::release_recording(Recording& rec) {
    if (!rec.capture)
        return;
    for (FrameCaptureOp& op : rec.capture->ops) {
        for (FrameCaptureSlice& s : op.slices)
            free_slice(s);
        for (auto& d : op.gpu_dumps)
            free_slice(d.staging);
        for (auto& src : op.sources) {
            if (!rec.capture->written.load() || !src.gpu.map) {
                std::lock_guard<std::mutex> lock(source_mutex_);
                source_images_.erase(src.image->image_id);
            }
            free_slice(src.gpu);
            src.image->release();
        }
        if (op.packet) {
            release_packet_trace(op.packet->trace);
            for (auto& s : op.packet->pre_spans)
                free_slice(s.staging);
            for (auto& b : op.packet->buffers)
                free_slice(b.post_staging);
            for (auto& im : op.packet->images) {
                free_slice(im.pre_staging);
                free_slice(im.post_staging);
                if (im.image) {
                    im.image->release();
                    im.image = nullptr;
                }
            }
            op.packet.reset();
        }
    }
    free_slice(rec.capture->readable_views);
    rec.capture.reset();
}

} // namespace host::gfx
