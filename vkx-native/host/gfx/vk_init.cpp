#include <cstdlib>
#include "gfx/radeon_fg.h"
#include "gfx/anr_fg.h"
#include "gfx/rtx_compat.h"
#include "gfx/wayland_game.h"
#include "diag/diag.h"

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <utility>
#include <vector>

#include "gfx/d3d12_xs_internal.h"
#include "gfx/gfx_auditor.h"
#include "gfx/hitch_report.h"
#include "gfx/memory/unmap_ranges.h"
#include "gfx/rt_registry.h"
#include "gfx/textures/texture_commit_tracker.h"
#include "gfx/vk_backend.h"
#include "gfx/descriptor_guard.h"
#include "gfx/vk_present_state.h"
#include "mem/xmem.h"
#include "os/clock.h"
#include "os/thread.h"

namespace host::gfx {

// ---------------------------------------------------------------- device
VkDeviceContext::~VkDeviceContext() {
    shutdown();
}

uint32_t VkDeviceContext::find_memory_type(uint32_t bits, VkMemoryPropertyFlags props) const {
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mem_props_.memoryTypes[i].propertyFlags & props) == props)
            return i;
    return UINT32_MAX;
}

void VkDeviceContext::mark(const char* step) {
    const uint64_t now = os::mono_ns();
    if (step)
        setup_ns_.emplace_back(step, now - mark_ns_);
    mark_ns_ = now;
}

memory::Options VkDeviceContext::memory_options() {
    memory::Options o;
    if (config_.use_explicit_memory_options) {
        o = config_.memory;
    } else {
        o.write_guard = config_.memory_write_guard;
        o.staging_pool_cap_bytes = config_.staging_pool_cap_bytes;
        o.vram_budget_bytes = config_.memory_vram_budget;
    }
    if (!o.describe_code)
        o.describe_code = config_.describe_code;
    if (!config_.diag.mem_watch_ranges.empty())
        o.mem_watch_ranges = config_.diag.mem_watch_ranges;
    o.alias_history = config_.fault.history;
    o.rebar_prefault = o.rebar_prefault && config_.memory_rebar_prefault;
    o.enable_rt_build_inputs = caps_.native_rt; // what the device negotiated
    if (!o.vram_budget_bytes)
        o.vram_budget_bytes = memory::kLiveVramBudget;
    // Off by default: on amdgpu the kernel's eviction and GTT figures are reported only, until proven in play.
    if (const char* e = std::getenv("GFX_AMDGPU_STEER"); e && *e == '1')
        o.amdgpu_steer = true;
    vram_budget_ = o.vram_budget_bytes;
    return o;
}

void VkDeviceContext::configure_checking_auditors() noexcept {
    GfxAuditor::instance().configure_for_checking_mode(checking_mode());
    textures::TextureCommitTracker::instance().set_checking(checking_mode());
    detile_spot_check_interval_.store(effective_detile_spot_check_interval(config_.diag, checking_mode()),
                                      std::memory_order_release);
}

bool VkDeviceContext::initialize(const VkBackendConfig& cfg) {
    if (device_)
        return true;
    config_ = cfg;
    if (config_.performance_history && !config_.performance_dir.empty() && config_.window_mode != WindowMode::Headless)
        present_capture_.enable_history(config_.performance_dir);
    if (config_.width == 0)
        config_.width = 1280;
    if (config_.height == 0)
        config_.height = 720;
    apply_standalone_env(config_);
    apply_anti_lag_pacer_env(config_);
    breadcrumbs_.mode.store(uint8_t(config_.diag.breadcrumb_mode), std::memory_order_relaxed);
    configure_bindless_checks();
    configure_checking_auditors();
    mark(nullptr);
    if (!host::mem::initialized()) {
        DIAG(gpu_init_failed, "type=memory_order");
        return false;
    }
    if (!create_instance_and_device()) {
        shutdown();
        return false;
    }
    config_.rtx_compat = rtx_compat::affected(phys_props_.vendorID, phys_props_.deviceName);
    if (config_.rtx_compat) {
        if (config_.display.hdr_mode == HdrMode::Auto)
            config_.display.hdr_mode = HdrMode::Off;
        DIAG_ALWAYS(gpu_device, "type=rtx_compat compute_votes=on hdr_mode=%u", unsigned(config_.display.hdr_mode));
    }
    mark("vkCreateDevice");
    // The GPU memory component: the one queue through the submitter, the change listener that marks detiled images
    // stale.
    const uint32_t mem_family = dedicated_transfer() ? transfer_family_ : family_;
    memory::DeviceContext mctx{instance_,
                               phys_,
                               device_,
                               family_,
                               &submitter_,
                               compute_family_,
                               mem_queue_,
                               mem_family,
                               /*host_query_reset=*/true,
                               caps_.zero_init_device_memory_ok};
    memory::Options mopt = memory_options();
    if (!gpu_memory_.initialize(mctx, mopt)) {
        DIAG(gpu_init_failed, "type=gpu_memory");
        shutdown();
        return false;
    }
    if (!create_breadcrumbs()) {
        shutdown();
        return false;
    }
    gpu_memory_ready_ = true;
    gpu_memory_.set_frame_arena_changed_hook(&VkDeviceContext::invalidate_frame_arena_cache_cb, this);
    gpu_memory_.slot2_checking().set_desc_image_resolver(&VkDeviceContext::resolve_slot2_desc_image_cb, this);
    render_sanity_sentinel_.configure(this, checking_mode());
    batch_exclusion_seen.store(false, std::memory_order_relaxed);
    held_indirect_scaled_seen.store(false, std::memory_order_relaxed);
    cs_inst_.override_flag.store(config_.diag.no_compute_batch ? 0 : -1, std::memory_order_relaxed);
    if (config_.diag.indirect_sentinel &&
        !indirect_sentinel_.init(*this, config_.diag.indirect_sentinel_max_groups,
                                 config_.diag.indirect_sentinel_max_draw)) {
        shutdown();
        return false;
    }
    if (config_.diag.draw_reemit || config_.diag.no_compute_batch || config_.diag.indirect_sentinel)
        DIAG_ALWAYS(gpu_device, "type=recording_probe reemit=0x%03x late_reset=%d compute_batch=%d indirect_sentinel=%d",
                    config_.diag.draw_reemit, config_.diag.late_draw_reset, instance_compute_runs_enabled(),
                    indirect_sentinel_.enabled());
    if (config_.diag.compute_reemit || config_.diag.null_table_zero_span || config_.diag.push_history ||
        config_.fault.nv_diagnostics || config_.diag.proven_paths)
        DIAG_ALWAYS(gpu_device, "type=push_probes proven_paths=%d native_ssbo=%d compute_reemit=%d "
                    "null_table_zero_span=%d push_history=%d nv_diagnostics=%d", config_.diag.proven_paths,
                    native_buffer_caps().supports_native_ssbo(), config_.diag.compute_reemit,
                    config_.diag.null_table_zero_span, config_.diag.push_history, nv_diagnostics_enabled_);
    if (config_.diag.indirect_guard || config_.diag.descriptor_guard || config_.diag.heap_watch ||
        config_.rt.no_update_compaction || config_.diag.no_batch_shader)
        DIAG_ALWAYS(gpu_device, "type=dispatch_controls guard=%d descriptor_guard=%d heap_watch=%d "
                    "no_update_compaction=%d no_batch_shader=%016llx", config_.diag.indirect_guard,
                    config_.diag.descriptor_guard, config_.diag.heap_watch, config_.rt.no_update_compaction,
                    static_cast<unsigned long long>(config_.diag.no_batch_shader));
    const bool dlss_requested = config_.dlss_sr_mode != DlssSrMode::Off || config_.dlss_fg_mode != DlssFgMode::Off ||
                                config_.dlss_rr || config_.dlss_nr;
    dlss_hook_checker_.set_enabled(checking_mode() || dlss_requested);
    mark("GPU memory component");
    {
        std::string why;
        if (!heaps_.init(phys_, device_, gpu_memory_.card(), why)) {
            char quoted[768];
            DIAG(gpu_init_failed, "type=descriptor_heaps text=%s", diag::quote(quoted, sizeof quoted, why.c_str()));
            shutdown();
            return false;
        }
        // Reserve the internal depth-upscale sampler deterministically before any device / `samplers.bin` /
        // async `UtilityPrebuild` runs so background utility prebuilds can never race literal sampler indices.
        init_depth_upscale_sampler();
        native_buffer_caps_.buffer_descriptor_stride = heaps_.buffer_stride();
        native_buffer_caps_.texel_descriptor_stride = heaps_.image_stride();
        native_buffer_caps_.storage_buffer_capacity = heaps_.storage_buffer_capacity();
        native_buffer_caps_.uniform_texel_capacity = heaps_.uniform_texel_capacity();
        native_buffer_caps_.storage_texel_capacity = heaps_.storage_texel_capacity();
        native_buffer_caps_.max_push_data_size = heaps_.max_push_data_size();
        {
            std::unique_lock<std::shared_mutex> lock(nb_.view_mutex);
            const uint32_t caps[kBufferViewPoolCount] = {
                heaps_.storage_buffer_capacity(),
                heaps_.uniform_texel_capacity(),
                heaps_.storage_texel_capacity(),
                heaps_.uniform_buffer_capacity(),
            };
            for (size_t p = 0; p < kBufferViewPoolCount; ++p) {
                nb_.view_slots[p].slots.assign(caps[p], nullptr);
                nb_.view_slots[p].hand = 1u;
                nb_.view_slots[p].max_slot = 0u;
            }
        }
        heaps_.set_buffer_pressure_callback([this](NativeBufferViewKind kind, uint64_t comp, uint32_t target) {
            return evict_buffer_views_under_pressure_locked(kind, comp, target);
        });
        if (bindless_check_enabled()) {
            DIAG_ALWAYS(gpu_bindless_check, "phase=init mode=%s checking=%d quarantine=%llu",
                        bindless_check_mode() == BindlessCheckMode::Stop ? "stop" : "warn", int(checking_mode()),
                        static_cast<unsigned long long>(heaps_.quarantine_serials()));
        }
    }
    {
        std::string why;
        if (!root_tables_.init(device_, gpu_memory_.card(), why)) {
            char quoted[768];
            DIAG(gpu_init_failed, "type=root_table text=%s", diag::quote(quoted, sizeof quoted, why.c_str()));
            shutdown();
            return false;
        }
        // Host safe page (push bytes 120-127 guarded-load safe-readable bytes and diagnostic header, 64 KiB immutable
        // zero span, and diagnostic fault ring for --loop-guard / --sampler-faults).
        if (!safe_page_.init(device_, gpu_memory_.card(), why)) {
            char quoted[768];
            DIAG(gpu_init_failed, "type=safe_page text=%s", diag::quote(quoted, sizeof quoted, why.c_str()));
            shutdown();
            return false;
        }
        if (config_.diag.descriptor_guard || config_.diag.heap_watch) {
            // Fixed binding in a separate set, never itself an indexed descriptor. Lasts as long as the heap.
            if (config_.diag.heap_watch && heaps_.max_push_data_size() < DescriptorGuard::kExpectedWordsOffset + 4) {
                DIAG(gpu_init_failed, "type=heap_watch step=push_bytes required=184");
                shutdown();
                return false;
            }
            {
                std::unique_lock<std::shared_mutex> lock(nb_.view_mutex);
                guard_slot_ = heaps_.add_storage_buffer(safe_page_.fault_buffer_address() + SafePage::kGuardOffset,
                                                        SafePage::kGuardBytes, 0);
            }
            if (!guard_slot_) {
                DIAG(gpu_init_failed, "type=descriptor_guard step=counter_slot");
                shutdown();
                return false;
            }
            DIAG_ALWAYS(gpu_device, "type=descriptor_limits image=%u sampler=%u ssbo=%u utexel=%u stexel=%u ubo=%u",
                        heaps_.image_capacity(), heaps_.sampler_capacity(), heaps_.storage_buffer_capacity(),
                        heaps_.uniform_texel_capacity(), heaps_.storage_texel_capacity(), heaps_.uniform_buffer_capacity());
        }
        if (caps_.native_rt) {
            const VkPipelineStageFlags2 rt_gfx_stages =
                VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
                VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT | VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                (caps_.mesh_shader ? VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT : VkPipelineStageFlags2{0});
            RtConfig rt_cfg = config_.rt;
            if (checking_mode())
                rt_cfg.check_invariants = true;
            if (!rt_manager_.init(
                    phys_, device_, gpu_memory_.card(), [this] { return submitted_serial(); },
                    [this] { return completed_serial(); }, why, caps_.native_rt_position_fetch, rt_cfg, rt_gfx_stages,
                    caps_.native_rt_maintenance1)) {
                char quoted[768];
                DIAG(gpu_init_failed, "type=rt_manager text=%s", diag::quote(quoted, sizeof quoted, why.c_str()));
                caps_.native_rt = false;
                caps_.native_rt_position_fetch = false;
            } else {
                std::lock_guard<std::mutex> lock(hooks_.unmap_mutex);
                rt_unmap_hook_id_ = 1;
            }
        }
        if (rt_manager_.ready())
            init_native_tlas_slots();
        const QueueSnapshot init_qs = snapshot_queues();
        fault_history_.on_host_fixed(heaps_.resource_address(),
                                     uint64_t(heaps_.image_capacity()) * heaps_.image_stride(), 0, 0, "host:res_heap",
                                     init_qs);
        fault_history_.on_host_fixed(heaps_.sampler_address(),
                                     uint64_t(heaps_.sampler_capacity()) * heaps_.sampler_stride(), 0, 0,
                                     "host:smp_heap", init_qs);
        fault_history_.on_host_fixed(root_tables_.gpu(0), root_tables_.bytes(),
                                     reinterpret_cast<uint64_t>(root_tables_.buffer()), 0, "host:root_tables", init_qs);
        fault_history_.on_host_fixed(safe_page_.word_address(), SafePage::kTotalBytes,
                                     reinterpret_cast<uint64_t>(safe_page_.buffer()), 0, "host:safe_page", init_qs);
        if (safe_page_.fault_buffer_address())
            fault_history_.on_host_fixed(safe_page_.fault_buffer_address(), SafePage::kGuardOffset + SafePage::kGuardBytes,
                                         reinterpret_cast<uint64_t>(safe_page_.fault_buffer()), 0,
                                         "host:diag_fault_buf", init_qs);
    }
    mark("descriptor heaps, root-table arena");
    gpu_memory_.set_unmap_listener(
        [this](const std::vector<memory::GpuMemory::UnmapRange>& unmapped) { on_memory_unmapped(unmapped); });
    // A memory wait past the limit is a hang like a queue's: say what the card had in flight first. The dump takes
    // only the retire lock, never the memory component's (the reporter may run under it).
    gpu_memory_.set_hang_reporter([this](const char* what) { report_stall(what, UINT32_MAX, 0, 0); });
    gpu_memory_.set_diag_observer(fault_memory_observer_ptr());
    safe_page_.configure_for_checking_mode(checking_mode(), config_.stop_on_sampler_fault);
    host::mem::set_observer(&gpu_memory_);

    VkSemaphoreTypeCreateInfo tci{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    tci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    sci.pNext = &tci;
    for (uint32_t q = 0; q < vk_queue_count_; ++q) {
        if (vkCreateSemaphore(device_, &sci, nullptr, &timelines_[q]) != VK_SUCCESS ||
            (dedicated_compute() &&
             vkCreateSemaphore(device_, &sci, nullptr, &submit_bufs_.family_bridge[q]) != VK_SUCCESS)) {
            shutdown();
            return false;
        }
    }
    if (vkCreateSemaphore(device_, &sci, nullptr, &present_timeline_) != VK_SUCCESS ||
        vkCreateSemaphore(device_, &sci, nullptr, &completion_.wake_sem) != VK_SUCCESS ||
        vkCreateSemaphore(device_, &sci, nullptr, &sync_cells_.frame_flag_sem) != VK_SUCCESS) {
        shutdown();
        return false;
    }
    for (uint32_t i = 0; i < kSyncCellCount; ++i) {
        sync_cells_.gen[i].store(1, std::memory_order_relaxed);
        sync_cells_.sem_seq[i].store(0, std::memory_order_relaxed);
        sync_cells_.state[i] = {};
        if (vkCreateSemaphore(device_, &sci, nullptr, &sync_cells_.sems[i]) != VK_SUCCESS) {
            shutdown();
            return false;
        }
    }
    {
        std::lock_guard<std::mutex> fl(sync_cells_.frame_flag_mutex);
        sync_cells_.frame_flag_closed = false;
    }
    name_debug_objects();
    if (debug_labels_.on()) {
        debug_labels_.name(device_, VK_OBJECT_TYPE_SEMAPHORE, reinterpret_cast<uint64_t>(sync_cells_.frame_flag_sem),
                           "frame_flag");
        for (uint32_t i = 0; i < kSyncCellCount; ++i)
            debug_labels_.name(device_, VK_OBJECT_TYPE_SEMAPHORE, reinterpret_cast<uint64_t>(sync_cells_.sems[i]),
                               "sync_cell_%u", i);
    }
    // Hardware counters (GFX_NVPERF): before the first recording, so range mode marks every segment.
    nvperf_.start(instance_, phys_, device_,
                  NvPerfQueue{queue_, family_, vk_queue_count_,
                              [this](std::function<void(VkQueue)> job) { submitter_.post(std::move(job)); },
                              [this](std::function<void(VkQueue)> job) { submitter_.run(job); }});
    segment_marks_ = debug_labels_.on() || nvperf_.ranges();
    // Memory the game frees is released only after our submissions across every active queue that may read it have
    // completed (direct + async compute).
    std::vector<memory::Reader> readers;
    readers.reserve(vk_queue_count_);
    for (uint32_t q = 0; q < vk_queue_count_; ++q)
        readers.push_back({
            timelines_[q],
            [this, q] { return q_submitted_[q].load(std::memory_order_acquire); },
            [this, q] {
                const uint64_t sub = q_submitted_[q].load(std::memory_order_acquire);
                const bool pending = q_unsubmitted_[q].load(std::memory_order_acquire) > 0 ||
                                     flushing_vk_queue_.load(std::memory_order_acquire) == q;
                return pending ? sub + 1 : sub;
            },
        });
    gpu_memory_.set_readers(std::move(readers));
    gpu_memory_.set_submission_fence([this] { return enqueued_serial_.load(std::memory_order_acquire); },
                                     [this] { return completion_.completed_serial(); },
                                     /*gpu_staged_overwrites=*/true);
    gpu_memory_.set_q0_serial_waiter([this](uint64_t serial) -> uint64_t {
        if (device_lost_.load(std::memory_order_acquire))
            return UINT64_MAX;
        ++detile_writer_waits_;
        wait_queue_serial(0, serial);
        uint64_t observed = 0;
        const auto res = vkGetSemaphoreCounterValue(device_, timelines_[0], &observed);
        if (res == VK_ERROR_DEVICE_LOST)
            stop_device_lost("vkGetSemaphoreCounterValue", 0, serial);
        if (res != VK_SUCCESS)
            stop_loudly("reading the queue 0 detile timeline failed", 0);
        return observed;
    });
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = family_;
    if (vkCreateCommandPool(device_, &pci, nullptr, &submit_bufs_.submit_pool) != VK_SUCCESS) {
        shutdown();
        return false;
    }
    // Pre-allocate and pre-warm fixup/RT command buffers at startup while VRAM is empty so runtime fixup
    // submissions recycle warm pushbuffers in O(1) without hitting NVIDIA RM allocation stalls under VRAM pressure.
    {
        std::vector<VkCommandBuffer> initial_fixups(kInitialFixupBuffers, VK_NULL_HANDLE);
        VkCommandBufferAllocateInfo fai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        fai.commandPool = submit_bufs_.submit_pool;
        fai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        fai.commandBufferCount = kInitialFixupBuffers;
        if (vkAllocateCommandBuffers(device_, &fai, initial_fixups.data()) != VK_SUCCESS) {
            shutdown();
            return false;
        }
        VkCommandBufferBeginInfo wbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        wbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        submit_bufs_.fixups.reserve(kInitialFixupBuffers);
        for (VkCommandBuffer cb : initial_fixups) {
            if (vkBeginCommandBuffer(cb, &wbi) == VK_SUCCESS)
                vkEndCommandBuffer(cb);
            submit_bufs_.fixups.push_back(FixupBuffer{cb, 0, 0});
        }
        submit_bufs_.fixup_cursor = 0;
        std::lock_guard<std::mutex> sl(stats_mutex_);
        stats_.fixup_buffers = submit_bufs_.fixups.size();
    }
    if (dedicated_compute()) {
        submit_bufs_.compute_submit_pool =
            make_command_pool(compute_family_, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT);
        if (!submit_bufs_.compute_submit_pool ||
            !create_boundary_command_buffer(submit_bufs_.compute_submit_pool, submit_bufs_.compute_host_cb) ||
            !create_fault_host_command_buffer(submit_bufs_.compute_submit_pool, submit_bufs_.compute_fault_host_cb)) {
            shutdown();
            return false;
        }
    }
    if (!create_boundary_command_buffer(submit_bufs_.submit_pool, submit_bufs_.batch_host_cb) ||
        !create_fault_host_command_buffer(submit_bufs_.submit_pool, submit_bufs_.fault_host_cb)) {
        shutdown();
        return false;
    }
    {
        VkCommandPoolCreateInfo dpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        dpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        dpci.queueFamilyIndex = present_family_;
        if (vkCreateCommandPool(device_, &dpci, nullptr, &present_->display_pool) != VK_SUCCESS) {
            shutdown();
            return false;
        }
    }
    init_command_pools();
    VkSemaphoreCreateInfo bsci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    for (auto& slot : present_->display_slots) {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = present_->display_pool;
        ai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(device_, &ai, &slot.cmd) != VK_SUCCESS ||
            vkCreateSemaphore(device_, &bsci, nullptr, &slot.acquire) != VK_SUCCESS) {
            shutdown();
            return false;
        }
    }
    {
        VkPushConstantRange range{VK_SHADER_STAGE_ALL, 0, 80}; // parameter block, then the dispatch block (dispatch.h)
        VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &range;
        if (vkCreatePipelineLayout(device_, &pli, nullptr, &program_layout_) != VK_SUCCESS) {
            shutdown();
            return false;
        }
    }
    mark("timeline, pools, semaphores");
    // The application's pipeline cache before the device's first pipeline (the probe below is it), and the probe built
    // through it. Found by the gfx-warm engineer (Astra, q73): the NVIDIA driver settles a device-wide compression
    // dictionary with the first pipeline created; a pipeline made with VK_NULL_HANDLE before the application's cache
    // exists leaves that cache's own dictionary unused, every pipeline compiled after is compressed with a newly
    // trained one that the saved file does not hold, and on the next start those records cannot be decompressed: a
    // third of the game's 54,000 pipelines compiled again on every start, and the cache file never grew.
    load_pipeline_cache(config_.pipeline_cache_file);
    {
        auto mix64 = [](uint64_t h, uint64_t v) noexcept {
            h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            return h;
        };
        // What shapes a pipeline keys the store; an extension that shapes none must not (the swapchain a window
        // adds, the plane copies of maintenance8, or the opt-in ray-query extensions which only affect shaders whose
        // SPIR-V already declares RayQueryKHR and therefore carry distinct content keys and RT-versioned aliases), or
        // the same 54,000 non-RT pipelines are compiled again each time GFX_NATIVE_RT flips. Nor does an extension
        // whose effect the store keys per pipeline: GFX_VRS's fragment shading rate shapes only graphics libraries,
        // whose alias and content keys carry it (library_alias_key, content_key_pr/fs), so flipping it leaves every
        // compute pipeline and the other mode's libraries in place.
        std::vector<std::string> sorted;
        for (const std::string& s : enabled_)
            if (s != VK_KHR_SWAPCHAIN_EXTENSION_NAME && s != VK_KHR_MAINTENANCE_8_EXTENSION_NAME &&
                s != VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME &&
                s != VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME && s != VK_KHR_RAY_QUERY_EXTENSION_NAME &&
                s != VK_KHR_RAY_TRACING_POSITION_FETCH_EXTENSION_NAME &&
                s != VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME)
                sorted.push_back(s);
        std::sort(sorted.begin(), sorted.end());
        uint64_t eh = 14695981039346656037ull;
        for (const std::string& s : sorted) {
            for (char c : s) {
                eh ^= uint8_t(c);
                eh *= 1099511628211ull;
            }
            eh = mix64(eh, 0xffu);
        }
        const uint64_t flags = (uint64_t(caps_.d16s8) << 0) | (uint64_t(caps_.depth_bias_exact) << 1) |
                               (uint64_t(caps_.conservative_raster) << 2) | (uint64_t(caps_.gpl) << 3) |
                               (uint64_t(caps_.uniform_control_flow) << 4) | (uint64_t(caps_.mesh_shader) << 5) |
                               (uint64_t(caps_.image_int64_atomics) << 6) | (uint64_t(caps_.pipeline_binary) << 7);
        eh = mix64(eh, flags);
        eh = mix64(eh, heaps_.image_stride());
        eh = mix64(eh, heaps_.sampler_stride());
        eh = mix64(eh, kNativeBufferAbiVersion);
        eh = mix64(eh, heaps_.buffer_stride());
        eh = mix64(eh, heaps_.storage_buffer_offset());
        eh = mix64(eh, heaps_.uniform_texel_offset());
        eh = mix64(eh, heaps_.storage_texel_offset());
        eh = mix64(eh, native_buffer_caps_.robust_storage_buffer_alignment);
        if (guard_slot_) {
            // A binary restore bypasses shader module creation. Never share it with uninstrumented pipelines.
            eh = mix64(eh, 0x6775617264000002ull);
            eh = mix64(eh, config_.diag.descriptor_guard | (uint64_t(config_.diag.heap_watch) << 1));
            eh = mix64(eh, guard_slot_);
            for (auto cap : {heaps_.image_capacity(), heaps_.sampler_capacity(), heaps_.storage_buffer_capacity(),
                             heaps_.uniform_texel_capacity(), heaps_.storage_texel_capacity(), heaps_.uniform_buffer_capacity()})
                eh = mix64(eh, cap);
        }
        // Not on NVIDIA's driver: 620.85.02 (RTX 5090) answers vkGetPipelineKeyKHR with a null create info by
        // filling 27 32-bit values into a 26-entry array in its own stack frame; the 27th lands on the caller's saved
        // rbx, which comes back changed (tools/pipeline_key_probe.c shows it without vkx; vkx phase3.md has the
        // disassembly). The global key only refines this hash: the store's fingerprint below already carries the
        // driver version and the pipeline cache UUID.
        if (caps_.pipeline_binary && procs_.get_pipeline_key && phys_props_.vendorID != 0x10de) {
            VkPipelineBinaryKeyKHR global_key{VK_STRUCTURE_TYPE_PIPELINE_BINARY_KEY_KHR};
            if (procs_.get_pipeline_key(device_, nullptr, &global_key) == VK_SUCCESS) {
                eh = mix64(eh, global_key.keySize);
                for (uint32_t i = 0; i < global_key.keySize && i < VK_MAX_PIPELINE_BINARY_KEY_SIZE_KHR; ++i)
                    eh = mix64(eh, global_key.key[i]);
            }
        }
        device_enable_hash_ = eh;
        if (caps_.pipeline_binary && !config_.pipeline_cache_file.empty()) {
            const size_t slash = config_.pipeline_cache_file.find_last_of("/\\");
            const std::string dir =
                slash == std::string::npos ? std::string(".") : config_.pipeline_cache_file.substr(0, slash);
            StoreFingerprint fp{};
            fp.vendor_id = phys_props_.vendorID;
            fp.device_id = phys_props_.deviceID;
            fp.driver_version = phys_props_.driverVersion;
            std::memcpy(fp.pipeline_cache_uuid, phys_props_.pipelineCacheUUID, sizeof fp.pipeline_cache_uuid);
            fp.layer_format_version = PipelineBinaryStore::kLayerFormatVersion;
            fp.device_enable_hash = device_enable_hash_;
            binary_store_.open(dir, fp);
        }
        // DIAGNOSTIC (perf-frametime): GFX_PROFILE_LAZY=1 keeps the store open (keys, aliases, first-draw deferral) but
        // stops using pipeline binaries: restores fail over to compiling from SPIR-V (warm driver shader cache) and
        // nothing is captured into the store.
        if (const char* lazy = std::getenv("GFX_PROFILE_LAZY"); lazy && lazy[0] == '1' && caps_.pipeline_binary) {
            caps_.pipeline_binary = false;
            std::fprintf(stderr, "[gfx] profile-lazy: pipeline binaries off, startup restores off\n");
        }
    }
    mark("pipeline cache");
    if (config_.fsr) {
        if (!fsr_) {
            shutdown();
            return false;
        }
        recorded_sr_.store(0, std::memory_order_relaxed);
        // Both SR providers use the same title FFX seam, but only DLSS starts NGX.
        dlss_sr_active_ = true;
        if (!config_.radeon_fg_dir.empty()) {
            std::string why;
            radeon_fg_ = RadeonFgRuntime::open(config_.radeon_fg_dir, L"/dev/null", instance_, phys_, device_,
                                               vkGetInstanceProcAddr, vkGetDeviceProcAddr, why);
            if (!radeon_fg_) {
                std::fprintf(stderr, "vkx: Radeon DLSS-G unavailable: %.240s; generation off\n", why.c_str());
                config_.motion_fg = false;
            } else {
                dlss_fg_active_ = true;
                dlss_fg_multi_frame_count_ = 1;
                dlss_fg_multi_frame_count_max_ = radeon_fg_->max_generated();
                DIAG_ALWAYS(gpu_device, "type=radeon_dlssg multiplier=2 pacing=software");
            }
        } else if (config_.motion_fg && !config_.intel_fg && !config_.anr_worker) {
            dlss_fg_active_ = true;
            dlss_fg_multi_frame_count_ = dlss_fg_multi_frame_count_max_ = 1;
            DIAG_ALWAYS(gpu_device, "type=%s multiplier=2 pacing=software", config_.amd_fg ? "amd_fg" : "motion_fg");
        }
        mark("FidelityFX");
    }
    // vkx: neural rendering alone starts NGX too (init_ngx_dlss sets DLSS-NR up; their condition left it out).
    if (config_.dlss_sr_mode != DlssSrMode::Off || config_.dlss_fg_mode != DlssFgMode::Off || config_.dlss_nr) {
        init_ngx_dlss();
        mark("NGX DLSS");
    }
    if (config_.anr_worker && !dlss_sr_active_) {
        std::fprintf(stderr, "vkx: ANR FG requires an active upscaler\n");
        shutdown();
        return false;
    }
    if (config_.anr_worker) {
        std::string why;
        auto anr = start_anr(config_.anr_worker, instance_, phys_, device_, why);
        if (!anr || anr->maximum < config_.anr_generated) {
            std::fprintf(stderr, "vkx: ANR FG unavailable: %s\n", anr ? "unsupported multiplier" : why.c_str());
            shutdown();
            return false;
        }
        radeon_fg_ = RadeonFgRuntime::from_anr(std::move(anr), phys_, device_, vkCmdPipelineBarrier);
        dlss_fg_active_ = true;
        dlss_fg_multi_frame_count_ = config_.anr_generated;
        dlss_fg_multi_frame_count_max_ = radeon_fg_->max_generated();
        DIAG_ALWAYS(gpu_device, "type=anr_fg multiplier=%u pacing=%s", config_.anr_generated + 1,
                    config_.display.fg_pacing ? "software" : "off");
    }
    if (config_.intel_fg && dlss_sr_active_) {
        dlss_fg_active_ = true;
        dlss_fg_multi_frame_count_ = dlss_fg_multi_frame_count_max_ = 1;
        DIAG_ALWAYS(gpu_device, "type=xefg multiplier=2 pacing=software");
    }
    // Denormal probe and GPU detiler compile compute pipelines through pipeline_cache_ lazily on first shader
    // translation / first detile, keeping cold device start-up to win_main free of shader compilation (~45 ms saved).
    const bool ok = surface_ ? create_swapchain(config_.width, config_.height)
                             : create_offscreen_target(config_.width, config_.height);
    if (!ok) {
        shutdown();
        return false;
    }
    mark(surface_ ? "swapchain" : "offscreen target");
    worker_pid_ = os::process_id();
    if (timestamp_valid_bits_) {
        VkQueryPoolCreateInfo ci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        ci.queryCount = 1;
        const VkResult result = vkCreateQueryPool(device_, &ci, nullptr, &profile_.metrics.pool);
        if (result == VK_ERROR_DEVICE_LOST)
            stop_device_lost("vkCreateQueryPool.metrics");
        if (result != VK_SUCCESS) {
            profile_.metrics.pool = VK_NULL_HANDLE;
            DIAG(gpu_metrics_unavailable, "operation=vkCreateQueryPool code=%d", int(result));
        } else {
            VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bci.size = 64;
            bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            VkResult rb_res = vkCreateBuffer(device_, &bci, nullptr, &profile_.metrics.readback_buf);
            if (rb_res == VK_SUCCESS) {
                VkMemoryRequirements req{};
                vkGetBufferMemoryRequirements(device_, profile_.metrics.readback_buf, &req);
                VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                ai.allocationSize = req.size;
                ai.memoryTypeIndex = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
                if (ai.memoryTypeIndex == UINT32_MAX)
                    rb_res = VK_ERROR_OUT_OF_HOST_MEMORY;
                else
                    rb_res =
                        gpu_memory_.card().allocate(memory::MemClass::Internal, ai, &profile_.metrics.readback_mem);
                if (rb_res == VK_SUCCESS)
                    rb_res =
                        vkBindBufferMemory(device_, profile_.metrics.readback_buf, profile_.metrics.readback_mem, 0);
                void* mapped = nullptr;
                if (rb_res == VK_SUCCESS)
                    rb_res = vkMapMemory(device_, profile_.metrics.readback_mem, 0, sizeof(uint64_t), 0, &mapped);
                if (rb_res == VK_SUCCESS && mapped) {
                    *static_cast<uint64_t*>(mapped) = 0;
                    profile_.metrics.readback_map = static_cast<const uint64_t*>(mapped);
                }
            }
            if (!profile_.metrics.readback_map) {
                if (profile_.metrics.readback_buf)
                    vkDestroyBuffer(device_, profile_.metrics.readback_buf, nullptr);
                if (profile_.metrics.readback_mem)
                    gpu_memory_.card().free(profile_.metrics.readback_mem);
                vkDestroyQueryPool(device_, profile_.metrics.pool, nullptr);
                profile_.metrics.readback_buf = VK_NULL_HANDLE;
                profile_.metrics.readback_mem = VK_NULL_HANDLE;
                profile_.metrics.pool = VK_NULL_HANDLE;
                DIAG(gpu_metrics_unavailable, "operation=frame_metrics_readback code=%d", int(rb_res));
            }
        }
    }
    init_frame_profiler();
    frame_capture_.init(this);
    completion_.stop = false;
    submit_q_.stop_worker.store(false, std::memory_order_release);
    present_->stop_worker.store(false, std::memory_order_release);
    image_reaper_.start();
    completion_thread_ = std::thread([this] { completion_loop(); });
    submit_q_.worker_thread = std::thread([this] { submit_worker_loop(); });
    present_->worker_thread = std::thread([this] { present_worker_loop(); });
    {
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(phys_, &mp);
        uint32_t dl_mask = 0;
        for (uint32_t i = 0; i < mp.memoryTypeCount && i < 32u; ++i)
            if (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                dl_mask |= (1u << i);
        device_local_memory_type_mask_ = dl_mask;
    }
    RtPlannedReqsResolver rt_res{};
    rt_res.user_ctx = this;
    rt_res.query_image = [](void* p, const D3D12ResourceDesc& d, RtPlannedMemoryReqs& out) {
        static_cast<VkDeviceContext*>(p)->query_planned_image_memory_requirements(d, out);
    };
    rt_res.query_buffer = [](void* p, uint64_t bytes, RtPlannedMemoryReqs& out) {
        static_cast<VkDeviceContext*>(p)->query_planned_buffer_memory_requirements(bytes, out);
    };
    rt_registry().set_planned_reqs_resolver(rt_res);
    rt_registry().set_checking_enabled(checking_mode());
    streamed_textures_ = std::make_unique<textures::StreamedTextureManager>(*this);
    {
        std::string st_why;
        if (!streamed_textures_->init(st_why)) {
            DIAG(gpu_vk_error, "operation=streamed_textures_init why=%s", st_why.c_str());
            streamed_textures_.reset();
        } else {
            textures::TextureRegistry::instance().set_backend(streamed_textures_.get());
        }
    }
    if (config_.log_probes) {
        ensure_denormal_probe();
        char uuid[VK_UUID_SIZE * 2 + 1]{};
        for (unsigned i = 0; i < VK_UUID_SIZE; ++i)
            std::snprintf(uuid + 2 * i, 3, "%02x", unsigned(phys_props_.pipelineCacheUUID[i]));
        DIAG_ALWAYS(gpu_device, "type=translation_probes flushes_denormals=%d contracts_const_mul=%d f2i_saturates=%d "
                    "log2_edges_exact=%d minmax_orders_zero=%d pack_half_rtz=%d shift_add_carry_wrong=%u "
                    "cache_uuid=%s gpl=%d eds3_fo_dynamic=%d vulkan_memory_model=%d raw_access_chains=%d "
                    "subgroup_partitioned=%d max_push_data=%u "
                    "history=%d checkpoints_requested=%d validation=%d sync_validation=%d mesh_preferred=%u",
                    caps_.flushes_denormals, caps_.contracts_const_mul, caps_.f2i_saturates, caps_.log2_edges_exact,
                    caps_.minmax_orders_zero, caps_.pack_half_rtz, caps_.shift_add_carry_wrong, uuid, caps_.gpl,
                    caps_.eds3_fo_dynamic, caps_.vulkan_memory_model_ok, caps_.raw_access_chains_ok,
                    caps_.subgroup_partitioned_ok, native_buffer_caps().max_push_data_size,
                    config_.fault.history, config_.fault.checkpoints, validation_enabled_, sync_validation_enabled_,
                    caps_.mesh_limits.preferred_invocations);
    }
    if (!config_.diag.placed_census_path.empty())
        placed_census_.configure(&gpu_memory_.card(), config_.diag.placed_census_path);
    return true;
}

void VkDeviceContext::ensure_denormal_probe() const {
    if (denormal_probed_.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::mutex> lock(denormal_init_mutex_);
    if (denormal_probed_.load(std::memory_order_relaxed))
        return;
    if (!const_cast<VkDeviceContext*>(this)->probe_denormals())
        stop_loudly("the denormal probe could not run on this device", 0);
    denormal_probed_.store(true, std::memory_order_release);
}

void VkDeviceContext::ensure_detiler() const {
    if (detiler_ready_.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::mutex> lock(detiler_init_mutex_);
    if (detiler_ready_.load(std::memory_order_relaxed))
        return;
    auto* self = const_cast<VkDeviceContext*>(this);
    if (!detiler_.create(
            phys_, device_, program_layout_,
            [self](uint32_t bits, VkMemoryPropertyFlags props) { return self->find_memory_type(bits, props); },
            pipeline_cache_, self->gpu_memory_.card())) {

        stop_loudly("the GPU detile's pipeline could not be made on this device", 0);
    }
    // Disabled by default (e6597cb16 visual-corruption hotfix): CPU memcpy into recycled 4,096-slot descriptor-heap
    // detile ring slots (res_.map) corrupts textures & lighting on RTX 5080 (driver 620.73.04) under pipelined q0
    // submissions even with HOST_WRITE -> COMPUTE/MEMORY_READ barriers (NVIDIA TIC cache stale across ring wrap).
    // Replacement: stage recycled detile descriptor-heap writes via GPU vkCmdCopyBuffer + TRANSFER_WRITE -> MEMORY_READ
    // (matching vk_submit_fixup.cpp rebinds) and prove with a pipelined (non-vkQueueWaitIdle) RTX 5080 ring-reuse test.
    if (false && self->procs_.cmd_push_data && self->heaps_.image_stride() != 0) {
        const uint32_t ring_base = self->heaps_.reserve_contiguous_image_slots(GpuDetiler::kHeapRingSlots);
        detiler_.enable_descriptor_heap(self->heaps_.image_stride(), ring_base,
                                        ring_base ? GpuDetiler::kHeapRingSlots : 0u, self->procs_.cmd_push_data);
    }
    detiler_.set_q0_timeline(
        [self]() -> uint64_t { return self->q_completed_[0].load(std::memory_order_acquire); },
        [self]() -> uint64_t {
            uint64_t v = self->q_completed_[0].load(std::memory_order_acquire);
            if (self->timelines_[0] != VK_NULL_HANDLE) {
                uint64_t hw = 0;
                if (vkGetSemaphoreCounterValue(self->device_, self->timelines_[0], &hw) == VK_SUCCESS && hw > v)
                    v = hw;
            }
            return v;
        });
    // Transition shared detiler spare images to GENERAL in a completed one-time submission before detiler_ready_ is
    // published so classic detile fixups and StreamedTextureManager can never race on UNDEFINED -> GENERAL.
    if (!self->run_now([self](VkCommandBuffer cmd) { (void)self->detiler_.init_spare_layouts(cmd); }))
        stop_loudly("initializing detiler spare image layouts failed", 0);
    detiler_ready_.store(true, std::memory_order_release);
}

bool VkDeviceContext::create_boundary_command_buffer(VkCommandPool pool, VkCommandBuffer& cmd) {
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(device_, &ai, &cmd) != VK_SUCCESS)
        return false;
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
    // The closing host-read dependency (attached once per batch when any segment wrote host-visible memory). The
    // entry dependency of each recording is its own first command (vk_translate.cpp, begin_segment_work).
    if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS)
        return false;
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &dep);
    return vkEndCommandBuffer(cmd) == VK_SUCCESS;
}

bool VkDeviceContext::create_fault_host_command_buffer(VkCommandPool pool, VkCommandBuffer& cmd) {
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(device_, &ai, &cmd) != VK_SUCCESS)
        return false;
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
    if (vkBeginCommandBuffer(cmd, &bi) != VK_SUCCESS)
        return false;
    // VM-03: Device-to-host memory dependency for SafePage's diagnostic fault mailbox (SHADER_WRITE ->
    // HOST_READ|WRITE) so quiescent CPU drains and slot clears observe every completed shader fault write without
    // flushing unrelated attachments or buffers.
    if (safe_page_.fault_buffer() != VK_NULL_HANDLE) {
        VkBufferMemoryBarrier2 bb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2};
        bb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        bb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
        bb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
        bb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT;
        bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bb.buffer = safe_page_.fault_buffer();
        bb.offset = 0;
        bb.size = VK_WHOLE_SIZE;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.bufferMemoryBarrierCount = 1;
        dep.pBufferMemoryBarriers = &bb;
        vkCmdPipelineBarrier2(cmd, &dep);
    }
    return vkEndCommandBuffer(cmd) == VK_SUCCESS;
}

void VkDeviceContext::shutdown() {
    present_capture_.stop();
    rt_registry().set_planned_reqs_resolver({});
    rt_registry().set_checking_enabled(false);
    if (submit_q_.worker_thread.joinable() || present_->worker_thread.joinable()) {
        wait_idle();
        {
            std::lock_guard<std::mutex> cl(cpu_read_.mutex); // nothing is delivered to the game's memory from here
            for (auto& c : cpu_read_.entries) {
                c->image->cpu_read.store(false, std::memory_order_release);
                c->dead = true;
                free_cpu_read_locked(*c);
                c->image->release();
            }
            cpu_read_.entries.clear();
            cpu_read_.count.store(0, std::memory_order_release);
            refresh_direct_cpu_read_bounds_locked();
        }
        {
            std::lock_guard<std::mutex> lock(submit_q_.mutex);
            submit_q_.stop_worker.store(true, std::memory_order_release);
        }
        submit_q_.cv.notify_all();
        submit_q_.space_cv.notify_all();
        {
            std::lock_guard<std::mutex> rl(present_->ring_mutex);
        }
        present_->ring_cv.notify_all();
        if (submit_q_.worker_thread.joinable())
            submit_q_.worker_thread.join();
        {
            std::lock_guard<std::mutex> pql(present_->queue_mutex);
            present_->stop_worker.store(true, std::memory_order_release);
        }
        present_->queue_cv.notify_all();
        present_->drained_cv.notify_all();
        if (present_->worker_thread.joinable())
            present_->worker_thread.join();
    }
    // Waiters on parked lanes are now drained and submit_q_.worker_thread has exited: close FrameFlag / sync-cell hook
    // admission and wait for any active publisher to return BEFORE draining submitter_, idling q0, and destroying
    // sync_cells_.frame_flag_sem / sync_cells_.sems.
    unregister_active_sync_ctx(this);
    {
        std::lock_guard<std::mutex> fl(sync_cells_.frame_flag_mutex);
        sync_cells_.frame_flag_closed = true;
    }
    if (completion_thread_.joinable()) {
        wait_idle();
        completion_.request_stop(device_);
        completion_thread_.join();
    }
    image_reaper_.stop(); // what the completion thread handed it is destroyed; from here deletion is inline
    nvperf_.stop();       // its session's queue calls go through the submitter, still running
    segment_marks_ = false;
    if (device_) {
        submitter_.wait_idle(); // what is posted is submitted before the device idles
        if (vkDeviceWaitIdle(device_) == VK_ERROR_DEVICE_LOST)
            stop_device_lost("vkDeviceWaitIdle");
        for (uint32_t q = 0; q < vk_queue_count_; ++q)
            retire_queue_through(q, UINT64_MAX);
        retire_present_through(UINT64_MAX);
        shutdown_hitch_reporter();
        shutdown_dump_writer();
        render_sanity_sentinel_.shutdown();
        indirect_sentinel_.shutdown();
        destroy_detile_spot_check_resources();
        report_bindless_check_summary_once();
        if (__builtin_expect(placed_census_enabled(), 0) && !placed_census_.emitted()) {
            const CensusReport rep = placed_census_.finalize(*this, /*once=*/true);
            if (!rep.headline_summary.empty()) {
                std::fprintf(stdout, "[gfx] %s\n", rep.headline_summary.c_str());
                std::fflush(stdout);
            }
        }
        bindless_set_teardown(true);
        for (Image* img : stale_)
            img->release();
        stale_.clear();
        for (Image* img : pending_init_)
            img->release();
        pending_init_.clear();
        for (PendingDescriptorRebind& rb : pending_rebinds_) {
            if (rb.is_publish)
                heaps_.end_publish(rb.index, submitted_serial());
            else
                heaps_.end_rebind(rb.index, submitted_serial());
            if (rb.old_image)
                rb.old_image->release();
            if (rb.image)
                rb.image->release();
        }
        pending_rebinds_.clear();
        discard_unsubmitted_direct_uploads(pending_direct_uploads_);
        rt_registry().on_device_shutdown(this);
        texture_readbacks_.clear();
        {
            std::vector<Image*> leftover;
            std::vector<RtPooledBuffer*> leftover_bufs;
            {
                std::lock_guard<std::mutex> lock(deferred_mutex_);
                for (auto& [serial, img] : deferred_images_)
                    leftover.push_back(img);
                deferred_images_.clear();
                for (auto& [serial, pb] : deferred_pooled_buffers_)
                    leftover_bufs.push_back(pb);
                deferred_pooled_buffers_.clear();
                deferred_min_ticket_.store(UINT64_MAX, std::memory_order_release);
            }
            for (Image* img : leftover)
                delete img;
            for (RtPooledBuffer* pb : leftover_bufs)
                delete pb;
        }
        destroy_image_slabs();
        {
            std::lock_guard<std::mutex> lock(placed_alias_mutex_);
            placed_alias_groups_.clear();
        }
        destroy_fg_resources();
        destroy_rr_resources();
        destroy_nr_resources();
        destroy_rt_local_shadow_unpack_resources();
        present_->perf_hud_draw.destroy(*this);
        present_->ui_draw.destroy(*this);
        present_->interface_snapshot.reset();
        present_->interface_plane_draw.destroy(*this);
        destroy_present_ring();
        destroy_swapchain();
        if (present_->offscreen_image)
            vkDestroyImage(device_, present_->offscreen_image, nullptr);
        if (present_->offscreen_memory)
            gpu_memory_.card().free(present_->offscreen_memory);
        present_->offscreen_image = VK_NULL_HANDLE;
        present_->offscreen_memory = VK_NULL_HANDLE;
        destroy_present_staging();
        destroy_tex_staging_pool();
        destroy_device_scratch_pool();
        for (auto& s : present_->display_slots) {
            if (s.acquire)
                vkDestroySemaphore(device_, s.acquire, nullptr);
            s.acquire = VK_NULL_HANDLE;
            s.cmd = VK_NULL_HANDLE;
            s.serial = 0;
        }
        for (Sampler* s : sampler_list_) {
            vkDestroySampler(device_, s->sampler, nullptr);
            delete s;
        }
        sampler_list_.clear();
        if (rt_unmap_hook_id_) {
            std::lock_guard<std::mutex> lock(hooks_.unmap_mutex);
            rt_unmap_hook_id_ = 0;
        }
        if (caps_.native_rt) {
            char q[512];
            DIAG_ALWAYS(gpu_shutdown_stats, "kind=rt_manager text=%s",
                        diag::quote(q, sizeof q, rt_manager_.format_stats().c_str()));
        }
        {
            const auto& p = unmap_prof_;
            const uint64_t batches = p.batches.load(std::memory_order_relaxed);
            if (batches > 0) {
                const auto& ns = memory::unmap_normalize_stats();
                std::fprintf(
                    stderr,
                    "[gfx] unmap listener: batches=%llu ranges=%llu(max=%llu) slow>=2ms=%llu "
                    "total=%.2fms(max=%.2fms) [norm=%.2fms(max=%.2fms,in=%llu->out=%llu) "
                    "bindless=%.2fms buf_views=%.2fms(lock=%.2f slots=%.2f views=%.2f) rt=%.2fms "
                    "slot70=%.2fms(lock=%.2f drain=%.2f overlap=%.2f collect=%.2f defer=%.2f) "
                    "other=%.2fms]\n",
                    static_cast<unsigned long long>(batches),
                    static_cast<unsigned long long>(p.ranges.load(std::memory_order_relaxed)),
                    static_cast<unsigned long long>(p.max_ranges.load(std::memory_order_relaxed)),
                    static_cast<unsigned long long>(p.slow_batches.load(std::memory_order_relaxed)),
                    p.total_ns.load(std::memory_order_relaxed) / 1e6, p.max_ns.load(std::memory_order_relaxed) / 1e6,
                    ns.total_ns.load(std::memory_order_relaxed) / 1e6, ns.max_ns.load(std::memory_order_relaxed) / 1e6,
                    static_cast<unsigned long long>(ns.in_ranges.load(std::memory_order_relaxed)),
                    static_cast<unsigned long long>(ns.out_ranges.load(std::memory_order_relaxed)),
                    p.bindless_ns.load(std::memory_order_relaxed) / 1e6,
                    p.buf_views_ns.load(std::memory_order_relaxed) / 1e6,
                    p.buf_views_lock_ns.load(std::memory_order_relaxed) / 1e6,
                    p.buf_views_slots_ns.load(std::memory_order_relaxed) / 1e6,
                    p.buf_views_views_ns.load(std::memory_order_relaxed) / 1e6,
                    p.rt_ns.load(std::memory_order_relaxed) / 1e6, p.slot70_ns.load(std::memory_order_relaxed) / 1e6,
                    p.slot70_lock_ns.load(std::memory_order_relaxed) / 1e6,
                    p.slot70_drain_ns.load(std::memory_order_relaxed) / 1e6,
                    p.slot70_overlap_ns.load(std::memory_order_relaxed) / 1e6,
                    p.slot70_collect_ns.load(std::memory_order_relaxed) / 1e6,
                    p.slot70_defer_ns.load(std::memory_order_relaxed) / 1e6,
                    p.other_hooks_ns.load(std::memory_order_relaxed) / 1e6);
            }
            unmap_prof_.reset();
        }
        {
            log_compute_instancing_stats();
            log_multi_draw_mesh_stats();
            const NativeBufferHeapStats nbs = native_buffer_stats();
            const auto ub = heaps_.buffer_partition_stats(DescriptorHeapStore::kUniformBufferViewKind);
            if (nbs.published_ssbo || nbs.published_utexel || nbs.published_stexel || ub.published) {
                char q[512];
                DIAG_ALWAYS(gpu_shutdown_stats, "kind=native_buffers pressure_evict=%llu text=%s",
                            static_cast<unsigned long long>(native_buffer_pressure_evictions()),
                            diag::quote(q, sizeof q, format_native_buffer_stats().c_str()));
            }
            if (const std::string ns = format_native_slot_stats(); !ns.empty()) {
                char q[768];
                DIAG_ALWAYS(gpu_shutdown_stats, "kind=native_slots text=%s", diag::quote(q, sizeof q, ns.c_str()));
            }
            heaps_.set_buffer_pressure_callback(nullptr);
            // Drain slot-owned NativeBufferView references (and any unsubmitted GPU null-copy owners on device loss)
            // before tearing down the view caches so every view's ownership count drops cleanly in reverse order.
            std::vector<NativeBufferView*> slot_views;
            {
                std::vector<DescriptorHeapStore::PendingGpuBufferNull> leftover_nulls;
                heaps_.take_pending_gpu_buffer_nulls(leftover_nulls);
                for (const auto& bn : leftover_nulls) {
                    if (bn.owner)
                        slot_views.push_back(static_cast<NativeBufferView*>(bn.owner));
                }
            }
            {
                std::lock_guard<std::mutex> lock(nb_.slot_mutex);
                for (size_t si = 0; si < vk_detail::kBufferSlotShards; ++si) {
                    for (const BufferSlotMeta& m : nb_.slots.shards[si].metas) {
                        if (m.native_view)
                            slot_views.push_back(m.native_view);
                    }
                }
                nb_.slots.clear();
                nb_.slot_count.store(0, std::memory_order_relaxed);
            }
            std::vector<NativeBufferView*> leftover_views;
            for (NativeBufferView* v : slot_views) {
                if (v->release_slot_only())
                    leftover_views.push_back(v);
            }
            {
                // Release NativeHeapWords map references and reset cached FrameArena heap indices before
                // `heaps_.shutdown()` so a re-initialized context cannot return stale indices from the old heap.
                std::vector<NativeHeapWords*> hw_release;
                {
                    std::lock_guard<std::mutex> lock(ns_.mutex);
                    hw_release.reserve(ns_.heap_words.size());
                    for (auto& [va, hw] : ns_.heap_words) {
                        (void)va;
                        if (hw)
                            hw_release.push_back(hw);
                    }
                    ns_.heap_words.clear();
                    ns_.arena_lo = 0;
                    ns_.arena_hi = 0;
                    ns_.window_count = 0;
                    ns_.windows.reset();
                    ns_.arena_ssbo.store(0u, std::memory_order_relaxed);
                    ns_.arena_checked.store(false, std::memory_order_relaxed);
                    ns_.fa_cache.cache_seq.store(0u, std::memory_order_relaxed);
                    ns_.fa_cache.layout_gen.store(2u, std::memory_order_relaxed);
                    ns_.fa_cache.guest_lo.store(0u, std::memory_order_relaxed);
                    ns_.fa_cache.guest_hi.store(0u, std::memory_order_relaxed);
                    ns_.fa_cache.dev_lo.store(0u, std::memory_order_relaxed);
                    ns_.fa_cache.dev_hi.store(0u, std::memory_order_relaxed);
                    ns_.fa_cache.suffix_guest_lo.store(0u, std::memory_order_relaxed);
                    ns_.fa_cache.suffix_guest_hi.store(0u, std::memory_order_relaxed);
                    ns_.fa_cache.suffix_dev_lo.store(0u, std::memory_order_relaxed);
                    ns_.fa_cache.arena_ssbo_idx.store(0u, std::memory_order_relaxed);
                    ns_.fa_cache.window_count.store(0u, std::memory_order_relaxed);
                    ns_.tlas_buffer_address = 0;
                }
                for (NativeHeapWords* hw : hw_release)
                    hw->release();
            }
            {
                std::unique_lock<std::shared_mutex> lock(nb_.view_mutex);
                for (auto& cache : nb_.view_caches)
                    cache.clear();
                for (auto& st : nb_.view_slots) {
                    for (NativeBufferView* v : st.slots) {
                        if (v)
                            leftover_views.push_back(v);
                    }
                    st.slots.clear();
                    st.hand = 1u;
                    st.max_slot = 0u;
                }
                nb_.view_intervals.clear();
                {
                    std::lock_guard<std::mutex> rlock(nb_.retire_mutex);
                    for (auto& [serial, v] : nb_.deferred_views)
                        leftover_views.push_back(v);
                    nb_.deferred_views.clear();
                    for (NativeBufferView* v : nb_.ready_delete_views)
                        leftover_views.push_back(v);
                    nb_.ready_delete_views.clear();
                    nb_.deferred_min_serial.store(UINT64_MAX, std::memory_order_release);
                    nb_.deferred_ready_count.store(0u, std::memory_order_release);
                }
            }
            for (NativeBufferView* v : leftover_views)
                delete v;
            ns_.ssbo_pins.store(0u, std::memory_order_relaxed); // their pins went with them
            {
                std::lock_guard<std::mutex> lock(nb_.pipeline_slots_mutex);
                nb_.pipeline_slots.clear();
                nb_.has_pipeline_slots.store(false, std::memory_order_relaxed);
            }
        }
        rt_manager_.shutdown();
        caps_.native_rt = false;
        caps_.native_rt_position_fetch = false;
        std::memset(frontiers_.last_rt_publish_serial, 0, sizeof(frontiers_.last_rt_publish_serial));
        std::memset(frontiers_.last_seen_rt_publish, 0, sizeof(frontiers_.last_seen_rt_publish));
        std::memset(frontiers_.last_waited_rt_reader_tlas, 0, sizeof(frontiers_.last_waited_rt_reader_tlas));
        std::memset(frontiers_.last_waited_rt_reader_as, 0, sizeof(frontiers_.last_waited_rt_reader_as));
        if (streamed_textures_) {
            textures::TextureRegistry::instance().set_backend(nullptr);
            streamed_textures_->shutdown();
            streamed_textures_.reset();
        }
        if (guard_slot_) {
            safe_page_.report_descriptor_guards(true);
            guard_slot_ = 0;
        }
        heaps_.shutdown();
        root_tables_.shutdown();
        safe_page_.shutdown();
        detiler_.destroy();
        detiler_ready_.store(false, std::memory_order_release);
        denormal_probed_.store(false, std::memory_order_release);
        if (program_layout_)
            vkDestroyPipelineLayout(device_, program_layout_, nullptr);
        for (const TwinConvertPipeline& p : twin_.pipelines)
            vkDestroyPipeline(device_, p.pipeline, nullptr);
        twin_.pipelines.clear();
        destroy_device_aux_pipelines();
        program_layout_ = VK_NULL_HANDLE;
        submit_bufs_.batch_host_cb = submit_bufs_.compute_host_cb = submit_bufs_.fault_host_cb =
            submit_bufs_.compute_fault_host_cb = VK_NULL_HANDLE;
        if (breadcrumbs_.mem) {
            vkUnmapMemory(device_, breadcrumbs_.mem);
            vkFreeMemory(device_, breadcrumbs_.mem, nullptr);
        }
        if (breadcrumbs_.buf)
            vkDestroyBuffer(device_, breadcrumbs_.buf, nullptr);
        breadcrumbs_.buf = VK_NULL_HANDLE, breadcrumbs_.mem = VK_NULL_HANDLE, breadcrumbs_.map = nullptr;
        if (submit_bufs_.compute_submit_pool)
            vkDestroyCommandPool(device_, submit_bufs_.compute_submit_pool, nullptr);
        submit_bufs_.compute_submit_pool = VK_NULL_HANDLE;
        submit_bufs_.compute_fixups.clear();
        submit_bufs_.compute_fixup_cursor = 0;
        for (auto& bridge : submit_bufs_.family_bridge) {
            if (bridge)
                vkDestroySemaphore(device_, bridge, nullptr);
            bridge = VK_NULL_HANDLE;
        }
        if (submit_bufs_.submit_pool)
            vkDestroyCommandPool(device_, submit_bufs_.submit_pool, nullptr);
        submit_bufs_.submit_pool = VK_NULL_HANDLE;
        submit_bufs_.fixups.clear();
        submit_bufs_.fixup_cursor = 0;
        frame_capture_.shutdown();
        finish_frame_profiler();
        if (profile_.metrics.readback_map)
            vkUnmapMemory(device_, profile_.metrics.readback_mem);
        if (profile_.metrics.readback_buf)
            vkDestroyBuffer(device_, profile_.metrics.readback_buf, nullptr);
        if (profile_.metrics.readback_mem)
            gpu_memory_.card().free(profile_.metrics.readback_mem);
        if (profile_.metrics.pool)
            vkDestroyQueryPool(device_, profile_.metrics.pool, nullptr);
        profile_.metrics.reset();
        if (auto& pic = present_->picture; pic.buffer || pic.memory) {
            if (pic.map)
                vkUnmapMemory(device_, pic.memory);
            if (pic.buffer)
                vkDestroyBuffer(device_, pic.buffer, nullptr);
            if (pic.memory)
                gpu_memory_.card().free(pic.memory);
            pic = {};
        }
        if (present_->display_pool)
            vkDestroyCommandPool(device_, present_->display_pool, nullptr);
        present_->display_pool = VK_NULL_HANDLE;
        shutdown_command_pools();
        // A pool writer can already be inside the hardware waiter. Join the memory workers
        // before destroying the timeline they observe.
        if (gpu_memory_ready_) {
            host::mem::set_observer(nullptr);
            gpu_memory_.set_frame_arena_changed_hook(nullptr, nullptr);
            gpu_memory_.slot2_checking().set_desc_image_resolver(nullptr, nullptr);
            gpu_memory_.set_diag_observer(nullptr);
            gpu_memory_.set_q0_serial_waiter({});
            gpu_memory_.shutdown();
            gpu_memory_ready_ = false;
        }
        for (uint32_t q = 0; q < kMaxQueues; ++q) {
            if (timelines_[q])
                vkDestroySemaphore(device_, timelines_[q], nullptr);
            timelines_[q] = VK_NULL_HANDLE;
        }
        if (present_timeline_)
            vkDestroySemaphore(device_, present_timeline_, nullptr);
        present_timeline_ = VK_NULL_HANDLE;
        present_vk_queue_ = VK_NULL_HANDLE;
        completion_.destroy_wake_semaphore(device_);
        if (test_seams_.gate)
            vkDestroySemaphore(device_, test_seams_.gate, nullptr);
        test_seams_.gate = VK_NULL_HANDLE;
        submitter_.stop();
        if (!device_lost_.load(std::memory_order_acquire) && queues_[0] != VK_NULL_HANDLE)
            vkQueueWaitIdle(queues_[0]);
        if (sync_cells_.frame_flag_sem)
            vkDestroySemaphore(device_, sync_cells_.frame_flag_sem, nullptr);
        sync_cells_.frame_flag_sem = VK_NULL_HANDLE;
        for (uint32_t i = 0; i < kSyncCellCount; ++i) {
            if (sync_cells_.sems[i])
                vkDestroySemaphore(device_, sync_cells_.sems[i], nullptr);
            sync_cells_.sems[i] = VK_NULL_HANDLE;
        }
        binary_store_.close();
        free_nvdict_cache();
        if (pipeline_cache_)
            vkDestroyPipelineCache(device_, pipeline_cache_, nullptr);
        pipeline_cache_ = VK_NULL_HANDLE;
        anti_lag_.shutdown();
        shutdown_dlss();
        radeon_fg_.reset();
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }
    if (surface_)
        vkDestroySurfaceKHR(instance_, surface_, nullptr);
    surface_ = VK_NULL_HANDLE;
    if (addr_messenger_) {
        auto rm = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance_, "vkDestroyDebugUtilsMessengerEXT"));
        if (rm)
            rm(instance_, addr_messenger_, nullptr);
        addr_messenger_ = VK_NULL_HANDLE;
    }
    if (messenger_) {
        auto rm = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance_, "vkDestroyDebugUtilsMessengerEXT"));
        if (rm)
            rm(instance_, messenger_, nullptr);
        messenger_ = VK_NULL_HANDLE;
    }
    if (instance_)
        vkDestroyInstance(instance_, nullptr);
    instance_ = VK_NULL_HANDLE;
    validation_enabled_ = false;
    sync_validation_enabled_ = false;
    if (window_state_.cursor_hidden_by_host) {
        SDL_ShowCursor();
        window_state_.cursor_hidden_by_host = false;
    }
    if (window_state_.window) {
        untag_wayland_game(window_state_.wayland_content);
        window_state_.wayland_content = nullptr;
        SDL_DestroyWindow(window_state_.window);
        window_state_.window = nullptr;
    }
    if (window_state_.sdl_initialized)
        SDL_QuitSubSystem(SDL_INIT_VIDEO);
    window_state_.sdl_initialized = false;
    {
        std::lock_guard<std::mutex> lock(hooks_.batch_unmap_mutex);
        hooks_.batch_unmap.clear();
        hooks_.batch_unmap_next = 1;
    }
    {
        std::lock_guard<std::mutex> lock(hooks_.map_tiles_applied_mutex);
        hooks_.map_tiles_applied.clear();
        hooks_.map_tiles_applied_next = 1;
    }
    shutdown_bindless_checks();
}

} // namespace host::gfx
