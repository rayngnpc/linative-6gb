#pragma once

// vkx_dlss::anr_interpolation with VKX_TEST_FG_HDR=1, or =menu to stop before
// feature creation. =phase moves a PQ ramp by eight output pixels per frame,
// checks the subrect at every phase, then measures CPU time without readback.
// =phase1440 uses 2560x1440 supply with 1712x960 render guidance.
// =wide checks a changing HUD on a 4K plane in a 3440x1412 HDR target.
// =wide-single checks captured and missing pre-UI guides with no separate plane.
// =queued enqueues the next opaque clear immediately after PresentX. =reuse
// puts the clear between the first and second draws of the burst instead.
// =fade checks hidden panels with black and residual RGB at coverage 0 and 1/255.
// =probe deliberately supplies opaque black panels over a lit scene at G1
// and verifies that the probe distinguishes source UI from ANR output.
// =probe-live runs the same check without synchronous ring readback.
// =probe-skip exposes a sampled-only source to verify the skipped reason.
// Real producer and display workers, no WSI or title data.
#include "diag/diag.h"
#include "gfx/vk_present_state.h"
#include "app/hooks/player_hooks.h"
#include <chrono>
#include <pthread.h>

namespace host::gfx {
struct DlssLifecycleTestAccess {
    // Inject only the Reflex driver calls. Drive the real simulation hook, policy
    // and slot-78 rate on the active headless device, without a swapchain.
    static uint32_t reflex_interval(VkDeviceContext& dev) {
        uint32_t minimum = UINT32_MAX;
        LowLatencyOps ops{};
        ops.user = &minimum;
        ops.set_sleep_mode = [](void* p, VkSwapchainKHR, const VkLatencySleepModeInfoNV* info) {
            *static_cast<uint32_t*>(p) = info->minimumIntervalUs;
            return VK_SUCCESS;
        };
        ops.create_timeline_semaphore = [](void*, VkSemaphore* out) {
            *out = reinterpret_cast<VkSemaphore>(1);
            return VK_SUCCESS;
        };
        ops.latency_sleep = [](void*, VkSwapchainKHR, const VkLatencySleepInfoNV*) { return VK_SUCCESS; };
        ops.set_marker = [](void*, VkSwapchainKHR, const VkSetLatencyMarkerInfoNV*) {};
        auto& ll = dev.low_latency();
        auto* policy = active_pacing();
        CHECK(policy && !ll.active());
        policy->set_frame_interval(16667, 1, 0);
        ll.init_with_ops(ops, LowLatencyMode::On, true);
        ll.attach_swapchain(reinterpret_cast<VkSwapchainKHR>(1));
        host::app::player_hooks_on_frame_trace_mark(100, 0x0b);
        CHECK(ll.sleeps() == 1 && policy->sim_origin_interval_us() == 16667);
        ll.shutdown();
        fprintf(stderr, "HDR test Reflex minimum=%u us host=%u us policy=%u generated=%u spacing=%d\n", minimum,
                policy->sim_origin_interval_us(), policy->fg_multi_frame_count(), dev.dlss_fg_multi_frame_count(),
                dev.config().display.fg_pacing);
        return minimum;
    }

    static int hdr_present(VkDeviceContext& dev, const char* mode) {
        const bool single = !std::strcmp(mode, "wide-single");
        const bool reuse = !std::strcmp(mode, "reuse");
        const bool queued = !std::strcmp(mode, "queued");
        const bool live = !std::strcmp(mode, "probe-live");
        const bool skip = !std::strcmp(mode, "probe-skip");
        const bool probe = live || skip || !std::strcmp(mode, "probe");
        const bool fade = !std::strcmp(mode, "fade");
        const bool wide = single || reuse || queued || probe || fade || !std::strcmp(mode, "wide");
        const bool menus_only = !std::strcmp(mode, "menu");
        const bool small = !std::strcmp(mode, "phase1440");
        const bool moving = small || !std::strcmp(mode, "phase");
        CHECK(!dev.is_windowed() && dev.dlss_fg_active());
        const uint32_t width = wide ? 3440 : 1794, height = wide ? 1412 : 1001;
        const uint32_t rw = small ? 1712 : 2560, rh = small ? 960 : 1440;
        const uint32_t sw = small ? 2560 : 3840, sh = small ? 1440 : 2160;
        auto make = [&](uint32_t w, uint32_t h, uint32_t format) {
            D3D12ResourceDesc desc{};
            desc.dimension = 3;
            desc.width = w;
            desc.height = h;
            desc.depth_or_array_size = desc.mip_levels = desc.sample_desc.count = 1;
            desc.format = format;
            desc.flags = 1;
            std::string why;
            auto* image = dev.create_image(desc, why);
            if (!image) fprintf(stderr, "test image: %s\n", why.c_str());
            CHECK(image);
            return image;
        };
        auto* picture = make(sw, sh, 24);
        const int active = wide ? 2510 : 1780, pad = (int(width) - active) / 2, step = 8;
        VkBuffer upload{};
        VkDeviceMemory storage{};
        if (moving) {
            VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            info.size = sw * 4;
            info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            VK(vkCreateBuffer(dev.device(), &info, nullptr, &upload));
            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(dev.device(), upload, &req);
            VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            alloc.allocationSize = req.size;
            alloc.memoryTypeIndex = dev.find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            VK(vkAllocateMemory(dev.device(), &alloc, nullptr, &storage));
            VK(vkBindBufferMemory(dev.device(), upload, storage, 0));
        }
        // A 128-pixel sawtooth after vkx scales the PQ image to its active
        // rectangle. Upload a single row and broadcast it to every line.
        auto ramp = [&](int frame) {
            std::vector<uint32_t> row(sw);
            for (unsigned x = 0; x < sw; ++x) {
                double pos = std::fmod((x + .5) * active / sw - .5 - step * frame + 1024., 128.);
                auto level = uint32_t(std::lround(1023 * (.15 + .7 * pos / 128.)));
                row[x] = 0xc0000000u | (level * 0x100401u);
            }
            CHECK(dev.run_now([&](VkCommandBuffer cmd) {
                vkCmdUpdateBuffer(cmd, upload, 0, row.size() * sizeof(row[0]), row.data());
                VkMemoryBarrier bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                bar.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 1, &bar, 0, nullptr, 0, nullptr);
                std::vector<VkBufferImageCopy> copies(sh);
                for (int y = 0; y < int(sh); ++y) {
                    copies[y].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    copies[y].imageOffset.y = y;
                    copies[y].imageExtent = {sw, 1, 1};
                }
                vkCmdCopyBufferToImage(cmd, upload, picture->image, VK_IMAGE_LAYOUT_GENERAL, copies.size(), copies.data());
            }));
        };
        auto* ui = make(3840, 2160, 28);
        auto* depth = make(rw, rh, 41);
        auto* motion = make(rw, rh, 34);
        auto* output = make(width, height, 24);
        auto* linear = make(sw, sh, 26); // R11G11B10_FLOAT HDR intermediate
        ViewKey key{};
        key.format = linear->format;
        key.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        std::string why;
        auto* view = dev.get_view(linear, key, why);
        CHECK(view);
        const auto linear_view = dev.ensure_image_view(view, &why);
        CHECK(linear_view);
        CHECK(picture->format == VK_FORMAT_A2B10G10R10_UNORM_PACK32);
        auto clear = [&](Image* image, float value, float alpha, float y = NAN) {
            CHECK(dev.run_now([&](VkCommandBuffer cmd) {
                VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                bar.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                bar.image = image->image;
                bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &bar);
                VkClearColorValue c{{value, std::isnan(y) ? value : y, value, alpha}};
                vkCmdClearColorImage(cmd, image->image, VK_IMAGE_LAYOUT_GENERAL, &c, 1, &bar.subresourceRange);
            }));
            image->initialized.store(true);
        };
        clear(picture, 0.f, 1);
        clear(ui, .5f, 0);
        clear(depth, .5f, 1);
        clear(motion, moving ? -float(step) / active : 0.f, 0, 0);
        clear(linear, wide ? 10.f : .2f, 1);
        PresentRequest request{};
        request.source = picture;
        request.src_rect = {0, 0, int(sw), int(sh)};
        request.interface_src_rect = {0, 0, 3840, 2160};
        request.color_space = kPresentHdr10;
        request.interface_plane = ui;
        request.capture_readback = true;
        auto show = [&] {
            bool shown = false;
            CHECK(dev.present(request, &shown) == 0 && shown);
            dev.drain_present_worker_for_test();
            dev.wait_present_timeline_drained_for_test();
        };
        // SDR blends ONE, ONE_MINUS_SRC_ALPHA. An additive menu is visible
        // over black even when nothing has written coverage to the alpha channel.
        show();
        const auto sdr = dev.last_readback();
        CHECK(sdr.width && sdr.height);
        const int additive = sdr.rgba8[((sdr.height / 2) * sdr.width + sdr.width / 2) * 4];
        fprintf(stderr, "SDR additive=%d\n", additive);
        CHECK(std::abs(additive - 128) <= 1);
        // Changing only the color-space flag would leave the offscreen target
        // RGBA8. Borrow the ten-bit image while the workers are drained instead.
        auto& target = *dev.present_;
        const auto old = target.offscreen_image;
        const auto old_extent = target.target_extent;
        const auto old_format = target.swapchain_format;
        const auto old_cs = target.swapchain_color_space;
        const bool old_fifo = target.swapchain_is_fifo.load();
        const bool old_initialized = target.offscreen_initialized;
        target.offscreen_image = output->image;
        target.offscreen_initialized = false;
        target.swapchain_format = output->format;
        target.target_extent = {width, height};
        target.swapchain_is_fifo = false;
        dev.display_target_format_ = output->format;
        dev.display_target_w_ = width;
        dev.display_target_h_ = height;
        dev.set_swapchain_color_space_for_test(VK_COLOR_SPACE_HDR10_ST2084_EXT);
        // The headless present needs the fitted WSI rectangle explicitly.
        request.dst_rect[0] = (pad + .25f) / width;
        request.dst_rect[2] = (width - pad + .25f) / width;
        clear(picture, .3f, 1);
        clear(ui, 0, 0);
        auto center = [&](const PresentedImageReadback& rb) {
            CHECK(rb.width == width && rb.height == height && rb.rgba8.size() == width * height * 4);
            return rb.rgba8[((height / 2) * width + width / 2) * 4];
        };
        const int mult = dev.dlss_fg_multi_frame_count() + 1;
        auto phase = [&](const PresentedImageReadback& rb, int frame, int index) {
            CHECK(rb.width == width && rb.height == height && rb.rgba8.size() == width * height * 4);
            double sum = 0, absolute = 0;
            int n = 0;
            for (int y = 64; y < int(height) - 64; y += 32) {
                for (int x = 64; x < active - 64; ++x) {
                    const int pos = (x - frame * step + 1024) % 128;
                    if (pos < 16 || pos >= 108) continue;
                    const double v = rb.rgba8[(y * width + x + pad) * 4] / 255.;
                    const double delta = (v - .15) * 128 / .7 - pos - step * (1. - double(index) / mult);
                    sum += delta;
                    absolute += std::abs(delta);
                    ++n;
                }
            }
            fprintf(stderr, "phase frame=%d slot=%d/%d bias=%.3f MAE=%.3f px\n", frame, index, mult,
                    sum / n, absolute / n);
            if (dev.config().anr_worker && index < mult) {
                for (int x = 0; x < pad; ++x) {
                    CHECK(rb.rgba8[((height / 2) * width + x) * 4] == 0);
                    CHECK(rb.rgba8[((height / 2 + 1) * width - 1 - x) * 4] == 0);
                }
            }
            return absolute / n;
        };
        auto thread_us = [](std::thread& t) {
            clockid_t id{};
            timespec ts{};
            CHECK(!pthread_getcpuclockid(t.native_handle(), &id) && !clock_gettime(id, &ts));
            return ts.tv_sec * 1.e6 + ts.tv_nsec / 1.e3;
        };
        // The acquire callback is real-only. The submit callback sees every
        // picture. Check actual display-worker order, not just ring contents.
        unsigned submitted = 0, before_real = 0;
        if (moving) {
            dev.set_present_test_hooks([&] { before_real = submitted; }, VK_SUCCESS);
            dev.set_present_submit_hook_for_test([&] { ++submitted; });
        }
        // Synthetic minimap and notification on the 4K plane. Alternate color
        // every frame so a missed draw or previous frame cannot pass by equality.
        constexpr VkClearRect patches[] = {{{{96, 1664}, {640, 384}}, 0, 1},
                                           {{{1408, 1024}, {512, 128}}, 0, 1}};
        auto paint = [&](VkCommandBuffer cmd, int frame, bool black) {
            ViewKey ui_key{};
            ui_key.format = ui->format;
            ui_key.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
            auto* source = dev.get_view(ui, ui_key, why);
            CHECK(source);
            VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            bar.srcQueueFamilyIndex = bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bar.oldLayout = black ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED;
            bar.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            bar.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            bar.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            bar.image = ui->image;
            bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &bar);
            VkRenderingAttachmentInfo color{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            color.imageView = dev.ensure_image_view(source, &why);
            CHECK(color.imageView);
            color.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            color.loadOp = black ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
            color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            VkRenderingInfo info{VK_STRUCTURE_TYPE_RENDERING_INFO};
            info.renderArea.extent = {3840, 2160};
            info.layerCount = info.colorAttachmentCount = 1;
            info.pColorAttachments = &color;
            vkCmdBeginRendering(cmd, &info);
            VkClearAttachment mark{};
            mark.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            if (black) mark.clearValue.color = {{0.f, 0.f, 0.f, 1.f}};
            else mark.clearValue.color = {{frame % 2 ? .9f : .45f, .35f, .65f, 1.f}};
            if (fade && (frame == 8 || frame == 9)) {
                // Both HUD locations should disappear. Leave bright stale RGB
                // in one of them, switching sides as coverage fades to zero.
                for (int j = 0; j < 2; ++j) {
                    const float rgb = j == frame % 2 ? .75f : 0.f;
                    mark.clearValue.color = {{rgb, rgb * .5f, rgb * .25f, frame == 8 ? 0.f : 1.f / 255}};
                    vkCmdClearAttachments(cmd, 1, &mark, 1, &patches[j]);
                }
            } else {
                vkCmdClearAttachments(cmd, 1, &mark, 2, patches);
            }
            vkCmdEndRendering(cmd);
        };
        unsigned clears = 0;
        VkCommandPool pool{};
        static thread_local VkCommandBuffer clear_cmd;
        if (reuse || queued) {
            fprintf(stderr, "queues graphics=%u display=%u compute=%u transfer=%u\n", dev.family_,
                    dev.present_family_, dev.compute_family_, dev.transfer_family_);
        }
        if (reuse) {
            // Force the tight interleave independently of worker scheduling:
            // G1 has read the UI but the real image and later slots have not.
            target.test_reuse_interface = [&](VkCommandBuffer cmd) {
                ++clears;
                paint(cmd, 0, true);
            };
        } else if (queued) {
            VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            pci.queueFamilyIndex = dev.queue_family();
            VK(vkCreateCommandPool(dev.device(), &pci, nullptr, &pool));
            VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            ai.commandPool = pool;
            ai.commandBufferCount = 1;
            VK(vkAllocateCommandBuffers(dev.device(), &ai, &clear_cmd));
            VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            begin.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
            VK(vkBeginCommandBuffer(clear_cmd, &begin));
            paint(clear_cmd, 0, true);
            VK(vkEndCommandBuffer(clear_cmd));
        }
        auto check_hud = [&](const PresentedImageReadback& real, const PresentedImageReadback& pic, int frame) {
            CHECK(pic.width == width && pic.height == height && real.rgba8.size() == pic.rgba8.size());
            unsigned mismatch = 0, bad = 0, borders = 0;
            for (unsigned y = 0; y < height; ++y) {
                for (unsigned x = 0; x < width; ++x) {
                    const size_t at = (y * width + x) * 4;
                    const int u = (int(x) - pad) * 3840 / active;
                    const int v = int(y) * 2160 / int(height);
                    bool hud = false, edge = false;
                    if (!single && !(fade && (frame == 8 || frame == 9))) {
                        for (const auto& patch : patches) {
                            const auto& rect = patch.rect;
                            const int dx = u - rect.offset.x, dy = v - rect.offset.y;
                            // Exclude the bilinear filter footprint from exact comparisons.
                            const int margin = std::min({dx, dy, int(rect.extent.width) - dx,
                                                        int(rect.extent.height) - dy});
                            hud |= margin >= 4;
                            edge |= margin >= -4;
                        }
                    }
                    if (hud) mismatch += (pic.rgba8[at] > pic.rgba8[at + 2]) != bool(frame % 2);
                    for (int c = 0; c < 3; ++c) {
                        const auto value = pic.rgba8[at + c];
                        if (int(x) < pad || int(x) >= pad + active) borders += value != 0;
                        else if (hud) mismatch += value != real.rgba8[at + c] || value < 60;
                        else if (!edge) bad += std::abs(int(value) - 76) > 4;
                    }
                }
            }
            fprintf(stderr, "HUD frame=%d center=%d bad=%u mismatch=%u borders=%u\n",
                    frame, center(pic), bad, mismatch, borders);
            CHECK(!mismatch && !bad && !borders);
        };
        const auto usage = ui->usage;
        if (skip) ui->usage &= ~VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        const auto events = probe ? host::os::memory_file() : -1;
        if (probe) {
            CHECK(events >= 0);
            diag::set_events_fd_for_test(events);
        }
        bool guide_ok = true;
        int opaque = 0;
        double max_error = 0, display_us = 0, submit_us = 0, wall_us = 0;
        constexpr int timed = 20;
        for (int i = 0; i < (menus_only ? 7 : moving ? 14 + timed : 12); ++i) {
            const bool meta = i >= 7 && (moving || i < 11);
            if (moving && meta) ramp(i - 7);
            if (i == 1) clear(ui, .25f, .5f); // normal premultiplied gray
            if (i == 2) clear(ui, 0, 0);
            if (i == 3) clear(ui, .5f, 1);
            if (i == 4) {
                clear(picture, 0, 1);
                clear(ui, .5f, 0); // same gray over black, contributed additively
            }
            if (i == 5) clear(picture, .3f, 1); // zero alpha must leave the background intact
            if (i == 6 || (wide && i == 11)) clear(ui, 0, 0);
            // Capture can run without an upscaler dispatch. The separate guide
            // must not replace the real frame on the no-metadata path.
            if (wide && meta) {
                if (single) request.interface_plane = nullptr;
                else CHECK(dev.run_now([&](VkCommandBuffer cmd) {
                    paint(cmd, i, false);
                    if (probe && i == 8) paint(cmd, i, true);
                }));
            }
            if (wide && !single && i == 8) clear(linear, 0.f, 1); // unrepresentative guide, no UI in the scene
            if (i >= 5 && (!wide || i != 9)) {
                DlssHudlessHdrParams hdr{};
                hdr.enabled = true;
                hdr.peak_nits = 456;
                Recording recording{};
                auto& capture = recording.dlss_hudless_captures.emplace_back();
                capture.source = linear;
                capture.written_in_list = capture.is_hdr = true;
                CHECK(dev.run_now([&](VkCommandBuffer cmd) {
                    CHECK(dev.dlss_fg_record_hudless_capture(cmd, linear, &hdr, linear_view,
                                                             &capture.src_rect, &capture.target));
                }));
                dev.dlss_fg_commit_hudless_captures_from_batch({&recording}, {}, dev.frame_number());
            }
            if (meta) {
                auto lock = dev.lock_dlss_mutex_for_test();
                CHECK(dev.ensure_fg_bundle_locked(width, height, target.swapchain_color_space, rw, rh, depth, motion));
                lock.unlock();
                DlssEvaluateDesc op{};
                op.depth = depth;
                op.motion_vectors = motion;
                op.render_width = rw;
                op.render_height = rh;
                op.camera_near = 1000;
                op.camera_far = .1f;
                op.camera_fov_y = 1.1f;
                if (moving) {
                    op.jitter_x = i % 2 ? .25f : -.25f;
                    op.jitter_y = -op.jitter_x;
                }
                op.mv_scale_x = rw;
                op.mv_scale_y = rh;
                op.frame_time_delta_ms = 16.67f;
                vk_detail::Retire retire{};
                CHECK(dev.run_now([&](VkCommandBuffer cmd) {
                    CHECK(dev.capture_fg_inputs_submit_locked(cmd, op, dev.frame_number(), retire));
                }));
            }
            // The producer and display worker own separate clocks. Don't time
            // test uploads, pixel readback, or the final GPU drain as display CPU.
            if (moving && i >= 14) {
                request.capture_readback = false;
                const auto begin = std::chrono::steady_clock::now();
                const double display = thread_us(target.worker_thread), submit = thread_us(dev.submit_q_.worker_thread);
                bool shown = false;
                CHECK(dev.present(request, &shown) == 0 && shown);
                display_us += thread_us(target.worker_thread) - display;
                submit_us += thread_us(dev.submit_q_.worker_thread) - submit;
                wall_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count();
                dev.wait_present_timeline_drained_for_test();
                continue;
            }
            if (live && meta) {
                request.capture_readback = false;
                show();
                request.capture_readback = true;
                continue;
            }
            submitted = before_real = 0;
            if (queued && meta) {
                // Called on the enqueuing thread after publishing Present, but
                // before the synchronous test readback wait. This is the next
                // title-style q0 Execute, not a blocking run_now on that thread.
                dev.set_present_observer([](uint64_t) noexcept {
                    VkResult result{};
                    CHECK(active_device()->execute(nullptr, 0, &result, clear_cmd));
                });
            }
            show();
            if (queued && meta) {
                dev.set_present_observer(nullptr);
                dev.wait_idle();
            }
            if (moving) {
                CHECK(before_real == (i > 7 ? unsigned(mult - 1) : 0u));
                CHECK(submitted == before_real + 1);
            }
            PresentedImageReadback rb;
            CHECK(dev.readback_offscreen_for_test(rb));
            const auto pics = dev.last_fg_readbacks();
            const int ring = center(dev.last_readback());
            fprintf(stderr, "HDR test frame=%d meta=%d ring=%d displayed=%d generated=%zu\n", i, meta,
                    ring, center(rb), pics.size());
            if (wide && meta) {
                fprintf(stderr, "HUD guide frame=%d supplied=%d used=%d\n", i, i != 9,
                        dev.dlss_fg_last_eval_for_test().had_hudless);
                guide_ok &= dev.dlss_fg_last_eval_for_test().had_hudless == (!single || i != 9);
                if (probe && i == 8) {
                    // A point inside the notification, away from filtering edges.
                    const size_t at = ((height / 2) * width + pad + active * 7 / 16) * 4;
                    CHECK(rb.rgba8[at] == 0);
                    for (const auto& pic : pics) CHECK(pic.rgba8[at] == 0);
                } else {
                    check_hud(rb, rb, i);
                    for (const auto& pic : pics) check_hud(rb, pic, i);
                }
            }
            if (moving && meta) {
                CHECK(pics.size() == (i == 7 ? 0u : unsigned(mult - 1)));
                for (unsigned j = 0; j < pics.size(); ++j) {
                    const double error = phase(pics[j], i - 7, j + 1);
                    // Native DLSS-G MFG takes two intervals to recover from a
                    // seed-only reset. ANR must align from its first generated slot.
                    if (dev.config().anr_worker || i >= 10) max_error = std::max(max_error, error);
                }
                CHECK(phase(rb, i - 7, mult) < .5);
                continue;
            }
            CHECK(center(rb) == ring && (ring > 60 || (probe && i == 8)));
            if (i == 3) opaque = ring;
            if (i == 4) CHECK(std::abs(ring - opaque) <= 1);
            if (i == 5) CHECK(std::abs(ring - opaque - 76) <= 1);
            if (!(wide && meta && !single) && (i == 0 || i == 2 || i >= 6)) CHECK(std::abs(ring - 76) <= 1);
            CHECK(pics.size() == (meta && i != 7 ? dev.dlss_fg_multi_frame_count() : 0));
            for (const auto& pic : pics) {
                fprintf(stderr, "HDR test generated=%u\n", unsigned(center(pic)));
                CHECK(center(pic) > 60 || (probe && i == 8));
            }
        }
        if (reuse) {
            target.test_reuse_interface = {};
            CHECK(clears == 3);
        }
        CHECK(guide_ok);
        dev.wait_idle();
        if (probe) {
            diag::set_events_fd_for_test(-1);
            const auto log = host::os::read_all(events);
            host::os::close(events);
            ui->usage = usage;
            const char* tag = skip ? "what=anr_ui_snapshot state=skipped reason=no_transfer_src"
                                   : "what=anr_ui_snapshot state=used reason=copied";
            const auto at = log.find(tag);
            CHECK(at != log.npos && log.find(tag, at + 1) == log.npos);
            const auto panel = log.find("zone=notification");
            if (skip) {
                CHECK(panel == log.npos);
            } else {
                CHECK(panel != log.npos);
                const auto line = log.substr(panel, log.find('\n', panel) - panel);
                fprintf(stderr, "diagnostic %s\n", line.c_str());
                CHECK(line.find("snapshot_diff=0 ") != line.npos);
                CHECK(line.find("real_ui_diff=0 gen_ui_diff=0 ") != line.npos);
                CHECK(line.find("opaque_black=32 ") != line.npos);
                CHECK(line.find("gen_final_black=" + std::to_string((mult - 1) * 32) + " ") != line.npos);
                CHECK(line.find("input_black=0 ") != line.npos);
                CHECK(line.find("gen_black=0 ") != line.npos);
                CHECK(line.find("real_final_black=32 ") != line.npos);
                CHECK(line.find("gen_only_black=0 ") != line.npos);
            }
        }
        if (pool) {
            vkDestroyCommandPool(dev.device(), pool, nullptr);
            clear_cmd = VK_NULL_HANDLE;
        }
        if (moving) {
            fprintf(stderr, "CPU %dx per present: gfx_present=%.1f us per burst=%.1f us gfx_submit=%.1f us wall=%.1f us\n",
                    mult, display_us / (timed * mult), display_us / timed, submit_us / timed, wall_us / timed);
            dev.set_present_test_hooks({}, VK_SUCCESS);
            dev.set_present_submit_hook_for_test({});
            vkDestroyBuffer(dev.device(), upload, nullptr);
            vkFreeMemory(dev.device(), storage, nullptr);
            const auto minimum = reflex_interval(dev);
            CHECK(minimum == 0);
            CHECK(max_error < .5);
            CHECK(active_pacing()->fg_multi_frame_count() == unsigned(mult - 1));
            if (const char* spacing = std::getenv("NATIV64_VKX_FG_PACING")) {
                if (!std::strcmp(spacing, "off")) CHECK(!dev.config().display.fg_pacing);
                if (!std::strcmp(spacing, "on")) CHECK(dev.config().display.fg_pacing);
            }
        }
        target.offscreen_image = old;
        target.target_extent = old_extent;
        target.swapchain_format = old_format;
        target.swapchain_is_fifo = old_fifo;
        target.offscreen_initialized = old_initialized;
        dev.display_target_format_ = target.swapchain_format;
        dev.display_target_w_ = old_extent.width;
        dev.display_target_h_ = old_extent.height;
        dev.set_swapchain_color_space_for_test(old_cs);
        for (Image* img : {picture, ui, depth, motion, output, linear}) img->release();
        return 0;
    }
};
} // namespace host::gfx
