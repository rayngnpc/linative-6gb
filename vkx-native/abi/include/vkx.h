/* vkx: the C ABI nativ64 links against. 0.1: version and lifecycle. 0.2: the memory manager (host::mem) and the
 * import table it answers. 0.3: VirtualQuery on the manager's memory, the graphics imports, the device. 0.4: the
 * translation provider (registered by vkx_start) and an ahead-of-time compute pipeline build. */
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The ABI version this library implements; nativ64 refuses a library whose major differs. */
#define VKX_ABI_MAJOR 0
#define VKX_ABI_MINOR 59 /* 0.59: the interface draws a plugin's own triangles (draw_lists) */

/* (major << 16) | minor. */
uint32_t vkx_abi_version(void);
/* A static, NUL-terminated description of the build (source revision, options). */
const char* vkx_build_info(void);

/* Callbacks nativ64 gives the library. struct_size says which fields the caller knows: a field past it is taken as
 * absent. All are required unless marked optional. */
typedef struct VkxHostCallbacks {
    uint32_t struct_size; /* sizeof(VkxHostCallbacks) */
    /* The calling title thread's last-error value (kernel32 SetLastError). */
    void (*set_last_error)(uint32_t code);
    /* One log line, without a trailing newline. Optional: stderr without it. */
    void (*log_line)(const char* line);
    /* 0.2. Optional. Runs fn(ctx) on the calling thread after giving it a TEB, %gs and static TLS, so the library may
     * call title code from a thread of its own; returns when fn returns, with the thread as it was. 0 when it ran.
     * Without it the library stops loudly when it would need one. */
    int32_t (*adopt_thread)(void (*fn)(void* ctx), void* ctx);
    /* 0.2. Optional. Writes text naming a title address (module+offset, symbol) into buf, NUL-terminated, for loud
     * stops. Without it addresses print as numbers. */
    void (*describe_address)(uint64_t address, char* buf, size_t len);
    /* 0.12. Optional. The host's PE loader for a DLL the library loads itself (DLSS-NR, nvngx_dlssnr.dll): maps and
     * binds the file at path, asking resolve(ctx, module, name) first for each import (an address binds it; 0: the
     * host's own), runs none of its code, and returns its base (image_size set), or 0 with why. */
    uint64_t (*load_module)(const char* path, uint64_t (*resolve)(void* ctx, const char* module, const char* name),
                            void* ctx, uint64_t* image_size, char* why, size_t why_len);
    /* 0.12. Runs the loaded module's TLS callbacks and DllMain(DLL_PROCESS_ATTACH) on a host thread (a TEB and static
     * TLS, its own included; also before the title runs). 0 when done, else why. */
    int32_t (*init_module)(uint64_t base, char* why, size_t why_len);
    /* 0.12. The address of the loaded module's export name, or 0. */
    uint64_t (*module_export)(uint64_t base, const char* name);
} VkxHostCallbacks;

/* 0 on success. Records the callbacks; starts nothing. */
int32_t vkx_init(const VkxHostCallbacks* host);
/* Undoes vkx_init. Safe to call without it. The memory manager, once started, stays: its windows hold title memory. */
void vkx_shutdown(void);

/* ---------------------------------------------------------------- 0.2: the memory manager */

typedef struct VkxMemConfig {
    uint32_t struct_size; /* sizeof(VkxMemConfig) */
    /* The title budget: "auto" (from host RAM), "stock" (Series X, 13.5 GiB) or a whole number of MiB. Null or empty:
     * "auto". */
    const char* title_budget;
    /* Non-zero: log VM calls of 1 ms or more (instead of 50 ms). */
    uint32_t trace_vm;
} VkxMemConfig;

/* Reserves the manager's address windows (3.5-4 GiB, 64 GiB-1 TiB, 1-2 TiB) and creates its frame file. Call before
 * anything else maps memory that could land there. 0 on success, -1 for a bad config or budget, -2 without
 * vkx_init. A window already in use stops the process loudly. A second call returns 0 and changes nothing. */
int32_t vkx_mem_start(const VkxMemConfig* config);
/* Non-zero once vkx_mem_start succeeded. */
int32_t vkx_mem_started(void);

/* The library's function for an import, or null. dll is matched without case and with or without ".dll". It
 * answers only after vkx_mem_start: xmem.dll (13 names); d3d12_xs.dll D3D12ConfigureVirtualMemoryX,
 * D3D12XboxCreateDevice, D3D12SerializeVersionedRootSignature and D3D12CreateRootSignatureDeserializer (0.3);
 * xg_xs.dll XGCreateTextureComputer and XGSuggestSwizzleMode (0.3). D3D12XboxCreateDevice stops loudly unless
 * vkx_start succeeded first. The functions use the Microsoft x64 calling convention and stay valid for the process. */
void* vkx_lookup_export(const char* dll, const char* name);

/* The executable's __XMemAllocationHooks__ export ({alloc, free}), or null for none. XMemAlloc and XMemFree go
 * through it once set, on the calling title thread. */
void vkx_mem_set_allocation_hooks(const void* table);

/* What vkx_mem_virtual_free and vkx_mem_virtual_protect did. */
#define VKX_MEM_NOT_OURS 0 /* not the manager's memory: the caller handles it as usual */
#define VKX_MEM_OK 1       /* done; for protect, *old_protect is written */
#define VKX_MEM_FAILED 2   /* the manager's memory, refused: the last error is set through set_last_error */

/* Non-zero when address lies in one of the windows or in memory the GPU side placed for the manager. Lock-free. */
int32_t vkx_mem_owns(uint64_t address);
/* kernel32 VirtualFree on the manager's memory: MEM_RELEASE, MEM_RELEASE|MEM_PRESERVE_PLACEHOLDER, MEM_DECOMMIT. */
int32_t vkx_mem_virtual_free(uint64_t address, uint64_t size, uint32_t free_type);
/* kernel32 VirtualProtect on the manager's memory. */
int32_t vkx_mem_virtual_protect(uint64_t address, uint64_t size, uint32_t new_protect, uint32_t* old_protect);

/* 0.3: kernel32 VirtualQuery on the manager's memory. The first 48 bytes are MEMORY_BASIC_INFORMATION's layout. */
typedef struct VkxMemQuery {
    uint64_t base_address;
    uint64_t allocation_base;
    uint32_t allocation_protect;
    uint16_t partition_id, reserved0;
    uint64_t region_size;
    uint32_t state; /* MEM_COMMIT 0x1000, MEM_RESERVE 0x2000, MEM_FREE 0x10000 */
    uint32_t protect;
    uint32_t type; /* MEM_PRIVATE 0x20000, or 0 when free */
    uint32_t reserved1;
    uint64_t xmem_flags; /* the XMemVirtualAlloc attributes and tag */
} VkxMemQuery;
/* VKX_MEM_OK and *out written, or VKX_MEM_NOT_OURS. A free page inside a window answers MEM_FREE with the size up to
 * the next region or the window's end. */
int32_t vkx_mem_virtual_query(uint64_t address, VkxMemQuery* out);

typedef struct VkxMemStats {
    uint32_t struct_size; /* sizeof(VkxMemStats), set by the caller */
    uint64_t regions;
    uint64_t frames_in_use; /* 64 KiB frames, physical and committed */
    uint64_t title_used_bytes;
    uint64_t title_budget_bytes;
    uint64_t mmap_calls;
    uint64_t mprotect_calls;
    uint64_t punch_calls;
} VkxMemStats;
/* 0 and *out filled, or -1 before vkx_mem_start or for a struct_size smaller than this version's. */
int32_t vkx_mem_stats(VkxMemStats* out);

/* The frame (a nonzero multiple of 16) mapped at the 64 KiB page holding address, or 0. */
uint64_t vkx_mem_frame_at(uint64_t address);

/* ---------------------------------------------------------------- 0.3: the device */

#define VKX_WINDOW_AUTO 0     /* from the GFX_* variables and the display, as the shared port reads them */
#define VKX_WINDOW_VISIBLE 1  /* an SDL3 window */
#define VKX_WINDOW_HIDDEN 2   /* an SDL3 window that is never shown */
#define VKX_WINDOW_HEADLESS 3 /* no window, no surface: an offscreen target */

/* 0.29. Optional diagnostics, zero keeps the host defaults. Frames start at first_frame,
 * relative to the first busy frame if busy_relative. A zero frame_count waits for F7.
 * Nonempty shader_hashes selects packet-only capture, limited per matching hash. */
typedef struct VkxDiagnostics {
    uint32_t fault_history, fault_checkpoints, sync_validation, log_probes;
    uint32_t first_frame, frame_count, busy_relative, shader_count;
    uint32_t packet_limit;
    /* 0.30, formerly reserved. Low 11 bits: graphics state groups. Bit 11 reproduces
     * the reported late push reset. Bits 12 and 13: no compute batching, indirect sentinel.
     * 0.32 bits 14..19: dispatch guard, descriptor guard, heap watch, no updateable BLAS
     * compaction, translated loop guard, translated sampler faults.
     * 0.35 bit 20: save the last minute of presentation timings during Play.
     * 0.38 bits 21..24: rebind heaps and push every byte before each dispatch (batched
     * runs included), replace null table-block push addresses with the zero span, NVIDIA
     * device diagnostics config, keep each dispatch's push bytes for the device-loss report.
     * Bit 25: vkd3d-proton paths (descriptor buffers, dxil-spirv control-flow shape, no raw
     * access chains), implying bits 21 and 22.
     * 0.41 bit 26 (diagnosis): no memory sharing in the render-target pool; each pooled target and buffer gets its own
     * memory. A host that does not know it leaves it clear; an older library refuses the start config.
     * 0.42 bit 27 (diagnosis, with checking): a read of a pooled render target whose bytes another target overwrote
     * is logged (gpu.rt_registry_info kind=alias_hazard_continue, reader and writer named, 64 distinct pairs) and the
     * run goes on, instead of stopping at the first one. */
    uint32_t recording_flags;
    uint64_t shader_hashes[8];
} VkxDiagnostics;

typedef struct VkxStartConfig {
    uint32_t struct_size; /* sizeof(VkxStartConfig) */
    uint32_t window_mode; /* VKX_WINDOW_* */
    uint32_t width, height; /* the window's and the presentation target's size; 0: 1280 x 720 */
    const char* window_title; /* null: "vkx" */
    /* The driver's pipeline cache file. Null or empty: none (the library's own default is not used). */
    const char* pipeline_cache_path;
    /* kernel32 SetEvent of the host, Microsoft x64 convention: fences signal the title's events through it.
     * Optional: without it a fence with an event stops loudly. */
    int32_t (*set_event)(void* handle) __attribute__((ms_abi));
    /* Non-zero: the Vulkan validation layers (off by default). */
    uint32_t validation;
    /* Non-zero: also read the GFX_* environment the shared port reads (vk_config_env.cpp). */
    uint32_t read_env;
    /* 0.4. A folder of built shader overrides (<hash>.spv and <hash>.desc, tools/build_overrides.py), or null/empty for
     * none: every program then goes through the translator. A 0.3 caller (a struct_size without this field) has none. */
    const char* shader_override_dir;
    /* 0.4. NVIDIA NGX: the folder holding the DLSS feature libraries (libnvidia-ngx-dlss*.so) and NGX's own data
     * folder. Null/empty: the shared port's defaults. No DLSS feature is enabled by these. */
    const char* dlss_feature_dir;
    const char* dlss_data_dir;
    /* 0.10. The window's events for the host's input (null: none). Called on the thread that pumps the window
     * (vkx_window_pump), except VKX_EVENT_VIEWPORT, which comes from the presenting thread. With it, the shared port's
     * F9/F10 diagnostic hotkeys are off (their keys go to the host). */
    void (*on_window_event)(const struct VkxWindowEvent* event);
    /* 0.10. The user closed the window (null: close requests are ignored). On the pumping thread. */
    void (*on_window_close)(void);
    /* 0.11. The desktop cursor over the window outside the relative mouse mode: 0 the shared port's rule (hidden after
     * idle time), 1 always hidden, 2 always shown. */
    uint32_t cursor;
    /* 0.13. The host's settings (a host that owns them leaves read_env 0). device_name: a part of the Vulkan device
     * name to run on (null/empty: the first discrete GPU). fullscreen: start in borderless fullscreen. DLSS:
     * dlss_sr 0 off, 1 DLAA, 2 quality, 3 balanced, 4 performance, 5 ultra performance; dlss_fg 0 off, 1..5 for 2x..6x;
     * dlss_rr, dlss_nr 0/1; dlss_preset the render preset (0 the default, 1.. A..); dlss_nr_dll the path of
     * nvngx_dlssnr.dll (null/empty: its search). NR's and RR's Vulkan extensions are enabled only when asked for. */
    const char* device_name;
    uint32_t fullscreen;
    uint32_t dlss_sr, dlss_fg, dlss_rr, dlss_nr, dlss_preset;
    const char* dlss_nr_dll;
    /* 0.19. The performance HUD on the presented picture (never in a frame the game reads): hud_level VKX_HUD_* to
     * start at, hud_corner VKX_HUD_TOP_LEFT..BOTTOM_RIGHT. F9 on vkx's window steps the level: off, bar (0.51), fps,
     * frame, full, off. A 0.18 caller starts with it off; F9 still works. A library older than 0.51 takes
     * VKX_HUD_BAR as off. compile_notice: a line "Building shaders: N in progress, M done" in the HUD's corner (under
     * the bar when that is the level) while the driver compiles pipelines (until 2 s after the last), at any level
     * (the full level names them in its panel instead): 0 the default (shown), 1 shown, 2 hidden. It is drawn on
     * presents only: while the title presents nothing, nothing shows it. */
    uint32_t hud_level, hud_corner;
    uint32_t compile_notice;
    /* 0.21. prebuild non-zero: the device of a prebuild (vkx_prebuild_shipped): the pipelines earlier runs used are not
     * restored at the start. pipeline_capture_path (null/empty: none): a run appends each graphics description it builds
     * there, once, with its programs (the shared port's pipelines.capture), under pipeline_capture_tag (the executable's
     * identity: a capture of another tag is started again); a prebuild reads it for the state the game draws each
     * pixel program with. */
    uint32_t prebuild;
    const char* pipeline_capture_path;
    const char* pipeline_capture_tag;
    /* 0.23. A PNG for the window's icon (SDL_SetWindowIcon: on Wayland through xdg_toplevel_icon_v1 where the
     * compositor has it). Null/empty: none, and the compositor picks one by the app id. */
    const char* window_icon_png;
    /* 0.24. HDR10 output: VKX_HDR_AUTO when the surface offers it and the compositor says the screen has HDR on,
     * VKX_HDR_ON whenever the surface offers it, VKX_HDR_OFF never. The title still picks HDR itself, from
     * XDisplayTryEnableHdrMode (vkx_display_hdr). */
    uint32_t hdr_mode;
    /* 0.25. The screen the window opens on, by its connector name (HDMI-A-1, as kscreen-doctor -o lists them), full
     * screen there. Null/empty: where the compositor puts it, as fullscreen says. */
    const char* output_name;
    /* 0.26. Frame capture into capture_dir (null/empty: off): nothing is taken until F7 on the window, which takes the
     * next two frames' passes (passes.tsv with each draw's pipeline and stage hashes). capture_watch, the syntax of
     * the shared port's GFX_CAPTURE_WATCH (<width>x<height>:<x>,<y>[:<radius>[,<vertical radius>]], radii up to
     * 256), takes every draw into an image of that size (or a half, quarter, eighth) as its own pass with the patch
     * around that pixel read after it. A second radius makes the patch a rectangle; older readers ignore it. */
    const char* capture_dir;
    const char* capture_watch;
    /* 0.27. Device diagnostics, applied before recording starts. A shorter struct or a zeroed
     * tail keeps checking off and list breadcrumbs. */
    uint32_t checking;
    uint32_t breadcrumbs; /* VKX_BREADCRUMBS_* */
    VkxDiagnostics diagnostics; /* 0.29: read only when the entire tail is present */
    /* 0.31: zero retains existing defaults. Reflex: 0 on, 1 off, 2 boost.
     * Software pacing applies only to actual generated bursts. Compute-only applies to
     * external overrides in both Prepare and Play. */
    uint32_t reflex, fg_pacing, custom_compute_only;
    uint32_t rt_pool_lookback; /* 0: unchanged, 1..8: additional earlier phases */
    /* Optional development profiling. No SDK files are bundled. */
    const char* nvperf;
    const char* nvperf_metrics;
    uint32_t profile_lazy; /* skip speculative restores during profiling, not an offline fill */
    uint64_t no_batch_shader; /* 0.32: one compute program hash, zero for none */
    uint32_t fsr; /* FFX seam: 0 off, 3 FSR 3.1, 4 FSR 4; 0.35: 5 XeSS, 6 preset M */
    float fsr_scale; /* fraction of each dimension to render, 0.33 .. 1 */
    const char* fsr_library; /* absolute FSR 4 sidecar and model paths, nullable */
    const char* fsr_assets;
    uint32_t motion_fg; /* 1 motion, 2 GPUOpen, 3 XeFG (0.35, also with DLSS SR) */
    /* Low-latency pacing on a card without Reflex, VKX_ANTI_LAG_*: AUTO (0) on, vkx picks the pacer; OFF (1) none.
     * 0.57: DRIVER (2) the driver's VK_AMD_anti_lag (never with frame generation); VKX (3) vkx's own pacer of the
     * graphics queue, also with frame generation. AUTO is VKX on RADV, DRIVER on other AMD drivers. */
    uint32_t disable_anti_lag;
    /* 0.36. Explicit installation, motion_fg=4 for Radeon DLSS-G 2x. */
    const char* radeon_fg_dir;
    /* 0.37. Panel only: 0 keeps the original alpha, 1..101 encode 0..100% transparency. */
    uint32_t hud_transparency_plus_one;
    /* 0.39. Swapchain present mode, VKX_VSYNC_*: AUTO lets vkx choose (FIFO with present timing, else MAILBOX),
     * ON always FIFO (each frame waits for a refresh), OFF never FIFO (MAILBOX, else IMMEDIATE). */
    uint32_t vsync;
    /* 0.40. motion_fg=5: ANR. Run serve on an adopted thread with Win64 NGX Vulkan
     * Init_Ext2, PopulateParameters_Impl, CreateFeature1, EvaluateFeature, ReleaseFeature,
     * Shutdown1 (in that order). The last argument resolves Win64 Vulkan imports
     * for the feature only. The callback and exports must outlive the device. */
    int (*anr_worker)(void (*serve)(void*, const uintptr_t*), void*, void* (*)(const char*));
    uint32_t anr_generated; /* 1..5 between successive rendered frames */
    /* 0.43, in former tail padding. With recording bit 26: which pool items lose memory sharing, to bisect the one
     * whose sharing does harm. Bits 0..3 kind (1 index range in plan order, 2 lifetime meets a phase range,
     * 3 buffers, 4 images), 4..15 low, 16..27 high (inclusive), 28..31 the tag 0xA. Untagged: every item. */
    uint32_t rt_pool_isolate;
} VkxStartConfig;

#define VKX_BREADCRUMBS_LIST 0
#define VKX_BREADCRUMBS_OFF 1
#define VKX_BREADCRUMBS_FULL 2

#define VKX_HDR_AUTO 0
#define VKX_HDR_ON 1
#define VKX_HDR_OFF 2

#define VKX_ANTI_LAG_AUTO 0
#define VKX_ANTI_LAG_OFF 1
#define VKX_ANTI_LAG_DRIVER 2
#define VKX_ANTI_LAG_VKX 3

#define VKX_VSYNC_AUTO 0
#define VKX_VSYNC_ON 1
#define VKX_VSYNC_OFF 2

/* ---------------------------------------------------------------- 0.10: the window's input
 * vkx's window is an SDL3 one; these hand its events to the host without SDL types. */
enum {
    VKX_EVENT_KEY = 1,      /* code: the USB HID usage (SDL scancode); down; repeat */
    VKX_EVENT_BUTTON = 2,   /* code: 1 left, 2 middle, 3 right, 4 back (X1), 5 forward (X2); down; x, y */
    VKX_EVENT_MOTION = 3,   /* x, y; dx, dy the relative counts (unaccelerated in relative mode) */
    VKX_EVENT_WHEEL = 4,    /* x, y; dy notches away from the user (positive), dx to the right; whole: integer */
    VKX_EVENT_FOCUS = 5,    /* down: the window got (1) or lost (0) the keyboard */
    VKX_EVENT_POINTER = 6,  /* down: the pointer entered (1) or left (0) the window */
    VKX_EVENT_VIEWPORT = 7, /* width, height: the presented content's size; x, y, dx, dy: its rectangle in the
                             * window, normalised to [0, 1] */
    VKX_EVENT_RELATIVE = 8, /* down: the relative mouse mode is now on (1) or off (0), after vkx_window_set_relative_
                             * mouse (also when the request failed: down then says what holds) */
};
typedef struct VkxWindowEvent {
    uint32_t kind;
    int32_t down;
    uint32_t code;
    int32_t repeat;
    float x, y;   /* pointer position in window pixels */
    float dx, dy;
    int32_t whole;
    uint32_t width, height;
    uint32_t window_width, window_height; /* the window's size in pixels at the event */
} VkxWindowEvent;

/* Pumps the window's events (SDL's: only on the thread that called vkx_start), handing them to on_window_event and
 * on_window_close. wait_ms > 0 waits up to that long for the first. 1 pumped, 0 not that thread or no window, -1 before
 * vkx_start. */
int32_t vkx_window_pump(int32_t wait_ms);
/* Asks for the relative mouse mode on or off (the pointer captured and hidden, motion as relative counts). From any
 * thread; applied at the next pump, which reports VKX_EVENT_RELATIVE. -1 before vkx_start. */
int32_t vkx_window_set_relative_mouse(int32_t on);
/* 0.56. Shows the desktop cursor over the window while on is 1 (a host's menu over the game wants the pointer), whatever
 * the cursor rule of VkxConfig.cursor; 0 gives the window back to that rule. The relative mouse mode still hides it. From
 * any thread; applied at the next pump. -1 before vkx_start. */
int32_t vkx_window_show_cursor(int32_t on);

/* Registers the translation provider (the translator, with the overrides of shader_override_dir if any) and creates
 * the Vulkan device, the GPU memory side (host::mem's observer) and the window or offscreen target. Needs
 * vkx_mem_start first and must run before the title's first XMemVirtualAlloc. 0 on success (a second call returns 0
 * and changes nothing), -1 for a bad config, -2 without vkx_mem_start, -3 when the device did not start. */
int32_t vkx_start(const VkxStartConfig* config);
/* Non-zero once vkx_start succeeded and until vkx_stop. */
int32_t vkx_started(void);
/* Waits for the device and destroys it. Safe without vkx_start. */
void vkx_stop(void);

typedef struct VkxDeviceInfo {
    uint32_t struct_size; /* sizeof(VkxDeviceInfo), set by the caller */
    uint32_t vendor_id, device_id;
    uint32_t api_version;
    uint32_t window_mode; /* the mode in effect: VKX_WINDOW_VISIBLE, _HIDDEN or _HEADLESS */
    uint32_t native_ray_tracing;
    char device_name[256];
    /* 0.4. NGX support on this device without NGX init or any feature (NVSDK_NGX_VULKAN_GetFeatureRequirements):
     * 0 supported, else NGX's FeatureSupported bits; 0xffffffff not known (no SDK in this build, or the query failed).
     * ngx_sdk is non-zero when the library was built with the NGX SDK (otherwise its DLSS paths are stubs). */
    uint32_t ngx_sdk;
    uint32_t ngx_sr, ngx_fg, ngx_rr;
    /* 0.9: VK_EXT_map_memory_placed on this device (the extension listed; its memoryMapPlaced feature), and whether
     * the GPU memory side can use the direct ReBAR frame arena (it cannot with placed maps). */
    uint32_t map_memory_placed_ext, map_memory_placed;
    uint32_t direct_frame_arena;
} VkxDeviceInfo;
/* 0 and *out filled, or -1 before vkx_start or for a struct_size smaller than this version's. */
int32_t vkx_device_info(VkxDeviceInfo* out);

/* 0.4: the translation provider's run line ("[translator] ..."), or null before vkx_start. Static until vkx_stop. */
const char* vkx_translator_line(void);

/* 0.4: builds the compute pipeline of a console compute program (a DXBC container with its PRIV root signature) the way
 * the title's own creation would, through the device's pipeline store, without running title code: the program is
 * translated by the provider and compiled by the driver. 1 built, 0 refused (why says why: no translation, no root
 * signature, a limit, the driver), -1 before vkx_start. why may be null. */
int32_t vkx_prebuild_compute(const void* container, uint64_t size, char* why, uint64_t why_len);

/* 0.18: the DLSS features the device started (the settings of vkx_start, NGX initialized at device start), and each
 * one created once at width x height and released again (bits: 1 SR, 2 FG, 4 RR, 8 NR). why: NGX's error for each
 * that did not start or create. -1 before vkx_start or for a short struct_size. */
typedef struct VkxDlssStatus {
    uint32_t struct_size; /* sizeof(VkxDlssStatus), set by the caller */
    uint32_t active_mask;  /* started at device start: 1 SR, 2 FG, 4 RR, 8 NR */
    uint32_t created_mask; /* created at the probe's size */
    uint32_t fg_multi_frame_count; /* generated frames per real frame, as clamped to the card's maximum */
    char why[1024];
} VkxDlssStatus;
int32_t vkx_dlss_probe(uint32_t width, uint32_t height, VkxDlssStatus* out);

/* 0.19: the performance HUD. Levels: off, the frame rate, frame timing, everything: each a panel in hud_corner.
 * 0.51: the bar, one strip across the top of the picture whatever the corner (frame rate, frame time, 1% low, a small
 * frame-time graph, card memory, the upscaler; as many figures as the picture's width holds). The numbers are not the
 * order F9 steps in: off, bar, fps, frame, full. */
#define VKX_HUD_OFF 0
#define VKX_HUD_FPS 1
#define VKX_HUD_FRAME 2
#define VKX_HUD_FULL 3
#define VKX_HUD_BAR 4
#define VKX_HUD_TOP_LEFT 0
#define VKX_HUD_TOP_RIGHT 1
#define VKX_HUD_BOTTOM_LEFT 2
#define VKX_HUD_BOTTOM_RIGHT 3
typedef struct VkxHudState {
    uint32_t struct_size; /* sizeof(VkxHudState), set by the caller */
    uint32_t level, corner;
    uint64_t presents_drawn; /* presents the HUD drew on since the start */
    uint64_t notice_presents; /* of all presents, the ones the compile notice was on */
    uint32_t compile_notice;  /* 1 shown while compiles run, 0 hidden */
    uint32_t compiling;       /* compiles under way at the last present */
} VkxHudState;
/* set_level VKX_HUD_* sets the level (as F9 would; -1, or a level this library does not have, leaves it); out (may be
 * null) gets the state. 0, or -1 for a short struct_size. Any thread. */
int32_t vkx_hud(int32_t set_level, VkxHudState* out);
/* Copy the host's UTF-8 menu snapshot. Newline separates rows; '>' marks a selected row.
 * Pass zero bytes to hide. No callbacks into the host from the display thread. */
void vkx_set_menu_text(const char* text, uint32_t bytes);
/* 0.50. The host's file reads for the full HUD's STORAGE rows, as running counts since the start. The host pushes them
 * (at most a few times a second, from any thread); the HUD turns them into rates. Before the first push the rows stay
 * hidden. cache_limit 0: the host has no read cache, and its row stays hidden. */
typedef struct VkxHudStorage {
    uint32_t struct_size;     /* sizeof(VkxHudStorage), set by the caller */
    uint64_t file_bytes;      /* bytes read from the game's files */
    uint64_t cache_limit;     /* the read cache's bound in bytes, 0 for no cache */
    uint64_t cache_used;      /* what it holds now */
    uint64_t cache_hits;      /* reads it served */
    uint64_t cache_misses;    /* reads it did not hold */
    uint64_t cache_hit_bytes; /* bytes it served */
} VkxHudStorage;
/* 0, or -1 for a short struct_size. */
int32_t vkx_hud_storage(const VkxHudStorage* in);


/* ---------------------------------------------------------------- 0.21: the prebuild
 * The shared port's --prebuild-shipped fill (host/app/shipped_fill.cpp): every compute, vertex, mesh and pixel program
 * of the game's shipped pipeline list (read from shaders.rpf) built into the pipeline store before the title starts,
 * on many threads, so a run restores them instead of compiling them while the game loads. A stage already in the
 * store is not built again. Start the device with prebuild set and the run's pipeline cache first. */
#define VKX_STAGE_COMPUTE 0
#define VKX_STAGE_VERTEX 1
#define VKX_STAGE_MESH 2
#define VKX_STAGE_PIXEL 3
typedef struct VkxPrebuildStatus {
    uint32_t struct_size; /* sizeof(VkxPrebuildStatus), set by the caller */
    uint32_t stages;      /* in the shipped list */
    uint32_t asked, finished;
    uint32_t built[4], refused[4], failed[4]; /* by VKX_STAGE_*: refused is the translator's (no translation) */
    uint32_t guessed;     /* built with the defaults: no captured description names the program */
    uint32_t captured;    /* descriptions the capture gave */
    uint32_t compiled, restored; /* the store's driver compiles and hits so far */
    double seconds;
    char why[512];        /* the list's error, or the first failure */
} VkxPrebuildStatus;
typedef struct VkxPrebuildRequest {
    uint32_t struct_size; /* sizeof(VkxPrebuildRequest) */
    const char* shaders_rpf;  /* the package's shaders.rpf */
    const char* capture_path; /* null/empty: none (every state guessed) */
    const char* capture_tag;
    uint32_t threads; /* 0: the processors less two */
    uint32_t limit;   /* 0: every stage; else that many chosen across sizes (a test's sample) */
    /* Optional: about once a second from a building thread, and once at the end. */
    void (*progress)(const VkxPrebuildStatus* status, void* ctx);
    void* ctx;
} VkxPrebuildRequest;
/* 0 every stage asked for built or refused by the translator; 1 some failed (out->why: the first); -1 before vkx_start,
 * without prebuild set, or for a short struct_size; -2 the list does not read (out->why). */
int32_t vkx_prebuild_shipped(const VkxPrebuildRequest* request, VkxPrebuildStatus* out);

/* 0.16: driver pipeline compiles under way now and finished since the start, any thread. A title thread blocked in
 * one makes no progress the title's hang detector can see; the host feeds the detector while either moves. */
void vkx_pipeline_compiles(uint32_t* in_flight, uint64_t* finished);

/* ---------------------------------------------------------------- 0.5: the storage bridge
 * The host's DirectStorage writes package reads into title memory through these. Page destinations (frame ids from
 * the manager's XMemAllocatePhysicalPages): vkx_storage_write_pages leases each frame (the GPU memory side's resolver
 * once vkx_start has run: it waits for GPU copies of those bytes; before, host::mem's pin_frames), writes through the
 * frame file's host view and reports the pages filled (or abandoned on failure) before it returns, so before the
 * request is complete. Address destinations: bracket the write with vkx_storage_host_write_begin/end. */

/* host::storage::StreamedTextureRequestTag field by field: which streamed texture a read is for. Set on the enqueuing
 * thread (by the stream observation hooks) before the title's EnqueueRequest; the host carries it with the request. */
typedef struct VkxStreamTag {
    uint64_t texture_ptr, handle_ptr, backing_gpu_va, backing_raw_va, first_dest_page_array;
    uint32_t dest_offset, read_bytes, chunk_offset, texture_generation;
    uint16_t layout_index, slot_index, slice_index;
    uint8_t group_first, group_last, target_rank, is_block_path, is_catalog_read;
    uint8_t reserved[3];
} VkxStreamTag; /* 72 bytes */

/* The calling thread's current tag: set (non-null) or cleared (null). */
void vkx_storage_set_thread_tag(const VkxStreamTag* tag);
/* 1 and *out filled when the calling thread has a tag, else 0. */
int32_t vkx_storage_thread_tag(VkxStreamTag* out);

#define VKX_STORAGE_OK 0
#define VKX_STORAGE_BAD_FRAME (-1)  /* a frame malformed, unallocated or freed: nothing written, leases released */
#define VKX_STORAGE_GENERATION (-2) /* a frame changed while leased: the request must fail */
#define VKX_STORAGE_BAD_SPAN (-3)   /* offset >= 64 KiB, or count does not match offset + bytes */
/* Writes `bytes` of `data` into frames[0..count) from `offset` in the first (one frame id per 64 KiB covered). */
int32_t vkx_storage_write_pages(const uint64_t* frames, uint64_t count, uint32_t offset, const void* data,
                                uint64_t bytes, const VkxStreamTag* tag);

/* A host write into title memory by address (a DirectStorage address destination, ReadFile, fread): opens guarded
 * pages before it; 0 when nothing is to be done (no device yet, or untracked memory). End it on the same thread. */
uint64_t vkx_storage_host_write_begin(uint64_t va, uint64_t bytes);
void vkx_storage_host_write_end(uint64_t token, int32_t written);

/* After each DirectStorage read ran or failed, before anything later of its queue: tagged reads (and every read in
 * checking mode) go to the texture registry (TextureRegistry::on_storage_completed). */
typedef struct VkxStorageCompletion {
    uint32_t struct_size; /* sizeof(VkxStorageCompletion) */
    const VkxStreamTag* tag; /* null: untagged */
    const char* file_path;   /* null for a memory source */
    uint64_t file_offset;
    uint32_t dest_size;
    uint64_t dest_va;        /* address destination, or 0 */
    const uint64_t* frames;  /* page destination's frame ids, or null */
    uint64_t frame_count;
    uint32_t page_offset;
    int32_t hresult;
} VkxStorageCompletion;
void vkx_storage_completed(const VkxStorageCompletion* c);

typedef struct VkxStorageStats {
    uint32_t struct_size; /* sizeof(VkxStorageStats), set by the caller */
    uint64_t page_writes, pages_written, bytes_written, tagged_writes;
    uint64_t lease_failures, generation_failures;
    uint64_t host_writes, completions, tagged_completions;
    uint64_t via_gpu_memory; /* page writes leased through the GPU memory side (the rest through pin_frames) */
    /* 0.14: tagged texel reads go to the texture manager's staging instead of pages (their DirectStorage's direct
     * texture path), detiled into the texture's image; the queued detiles are flushed before vkx_storage_completed
     * hands the read to the registry. staged_skips: already resident, nothing written. */
    uint64_t staged_writes, staged_skips, staged_flushes;
    /* 0.20: tagged texel page writes the staging declined (written to pages: no mip of the texture completes from
     * them), and address-destination texel reads offered through vkx_storage_stage_texels: staged, already resident,
     * declined. */
    uint64_t staged_declined, address_staged, address_skips, address_declined;
} VkxStorageStats;
/* 0 and *out filled (the 0.14 fields only when struct_size covers them); -1 for a struct_size smaller than 0.5's. */
int32_t vkx_storage_stats(VkxStorageStats* out);

/* 0.20: a tagged texel read whose destination is an address (title memory, already written there): its bytes go to the
 * texture manager's staging as a page read's do (their DirectStorage stages every tagged texel read). 1 staged, 2
 * already resident, 0 declined or not a texel tag. On the read's queue thread, before vkx_storage_completed. */
int32_t vkx_storage_stage_texels(const void* data, uint64_t bytes, const VkxStreamTag* tag);

/* 0.20: the streamed texture manager's counters since the start (a few of StreamedTextureManagerStats). */
typedef struct VkxTextureStats {
    uint32_t struct_size; /* sizeof(VkxTextureStats), set by the caller */
    uint64_t live_textures, populated_textures;
    uint64_t staging_chunks, staging_bytes, staging_waits;
    uint64_t skipped_resident, skipped_dead;
    uint64_t upload_batches, detiled_subresources, detiled_bytes, multi_chunk_mips;
    uint64_t rank_up_swaps, rank_down_swaps;
    uint64_t publish_calls, publish_null, deferred_upgrades;
    uint64_t copies_into_streamed;
    /* 0.22: skipped_dead split: the texture was detached, or replaced by a newer generation. */
    uint64_t skipped_dead_detached, skipped_dead_replaced;
} VkxTextureStats;
/* 0 and *out filled (the 0.22 fields only when struct_size covers them); -1 before vkx_start or for a struct_size
 * smaller than 0.20's. */
int32_t vkx_texture_stats(VkxTextureStats* out);

/* ---------------------------------------------------------------- 0.6: the observation hooks
 * The rules vkx needs placed in the title's executable (patterns, the stock bytes at each site, a jump to a vkx host
 * function or new bytes, and the addresses the host function needs) are vkx's; the host binds them through
 * vkx_hooks_bind, writes each bound rule's writes all or none, then calls vkx_hooks_applied for it. */

typedef struct VkxHookWrite {
    uint32_t rva;              /* where in the image */
    uint32_t expect_len;       /* the stock bytes there, checked before writing */
    const uint8_t* expect;
    const uint8_t* bytes;      /* what is written over the start of them */
    uint32_t bytes_len;
    uint64_t entry;            /* a jump: the vkx host function it goes to (bytes is its jmp [rip+0]); else 0 */
    uint32_t stub_len;         /* 0.7, a stub: the length of its code (vkx_hooks_stub_code); bytes is then e9 and NOPs,
                                * the host placing the code within 2 GiB and writing the rel32 after the e9 */
} VkxHookWrite;

typedef struct VkxHookSite {
    uint32_t struct_size;      /* sizeof(VkxHookSite), set by the caller */
    const char* name;
    const char* group;         /* "stream", "memory", "graphics" */
    int32_t bound;             /* 1: found once, stock bytes as expected, targets bound */
    int32_t wanted;            /* 0: not placed with these switches (why names the switch) */
    const char* why;           /* why it is not bound */
    uint32_t match_rva;        /* where its pattern matched */
    uint32_t stated_rva;       /* the address the rule states for its site (0: none), for the report */
    uint32_t write_count;
    const VkxHookWrite* writes;
    uint32_t target_count;
    int32_t ported;            /* 0.8: 0 when vkx does not carry the rule's handlers yet (wanted is then 0) */
} VkxHookSite;

/* 0.7: the run-time switches that decide which rules are placed (their host's HostPatchInputs and its feature
 * decisions). vkx_hooks_default_switches gives their host's defaults for a run with graphics, except that the
 * display layout switches (display size, ultrawide, preset) are off. */
typedef struct VkxHookSwitches {
    uint32_t struct_size;      /* sizeof(VkxHookSwitches), set by the caller */
    int32_t checking;          /* GPU memory checking mode: checking-only rules, and the SmallBlock trap */
    int32_t demand_slot2;      /* the demand-backed slot 2 heap: the memory.slot2_* rules */
    int32_t range_e;           /* the carved Range E layout: the memory.range_e_* and sub390 writer rules */
    int32_t budgets;           /* the host's memory budgets: the memory.budgets* rules */
    int32_t smallblock_check;  /* the SmallBlock freelist trap without checking mode */
    int32_t direct_frame_arena; /* the direct ReBAR frame arena: the memory.range_a_freelist and range_e_suffix rules */
    /* 0.9, graphics */
    int32_t reflex_markers;      /* Reflex frame markers (graphics.reflex-frame-trace) */
    int32_t viewport_perspective; /* the camera hook (graphics.viewport-perspective): ultrawide aspect, FOV */
    int32_t dlss_sr;             /* the DLSS seam: selector, sizing slot 10, FSR slot 15, the FFX import wrappers */
    int32_t dlss_rr_capture;     /* DLSS RR inputs (with dlss_sr) */
    int32_t dlss_hudless_capture; /* DLSS FG / NR HUD-less capture */
    int32_t dlss_rr_pretransp_capture; /* DLSS RR pre-transparency capture (with dlss_sr) */
    uint32_t display_width;      /* native display mode at this size (0: off): mode table, buffer budget, TAA2 */
    uint32_t display_height;
    int32_t ultrawide;           /* the ultrawide layout rules, at an ultrawide display_width/height */
    const char* graphics_preset; /* their preset name (null: "medium", nothing written) */
    /* 0.17, the player's settings (their --fps-limit, --fov, --fov-scale, the per-setting preset overrides) */
    uint32_t fps_limit;        /* frame-rate limit (0: the game's pacing); above 30 also the timing group's rules */
    int32_t frame_generation;  /* DLSS frame generation is on: Reflex paces, not the limit */
    int32_t fov_deg;           /* camera vertical FOV in degrees, 30..120 (0: the game's); with viewport_perspective */
    int32_t fov_scale_pct;     /* camera vertical FOV multiplier in percent, 50..180 (100: unchanged) */
    /* Per-setting overrides on top of the preset, "key=value" joined by ',' (null/empty: none). Keys: gi_quality,
     * shadow_quality, rt_shadows, reflection_quality, hair_quality, tessellation, volumetrics_quality, bvh_quality,
     * texture_quality, terrain_quality, tree_quality, grass_quality, water_quality, particle_quality,
     * population_density, ai_quality, physics_quality (preset|low|medium|high|ultra; rt_shadows preset|off|medium|
     * high|ultra), motion_blur, sharpen (preset|off|on), lod_scale (25..300, percent). An unknown key or value makes
     * vkx_hooks_bind return -2. */
    const char* preset_fields;
    /* 0.28. Request a separate 4K interface plane and its UI pool at other sizes or during frame generation
     * (default and absent: 1). Zero keeps the interface in the display buffer. */
    int32_t interface_plane;
    /* 0.44. The HUD at the screen edges on an ultrawide display (with ultrawide and the interface plane): the plane
     * takes the display's shape at 4K height (3440x1440: 5160x2160) instead of 3840x2160, so the title anchors the
     * HUD to the picture's edges (default and absent: 0, the HUD in a centred 16:9 area). */
    int32_t hud_edges;
    /* 0.44. The HUD's size with hud_edges, in percent of the 4K layout, 80..150 (0: 100). A smaller canvas draws it
     * larger. Read only with a struct_size covering it (an 0.43 struct's tail padding is where hud_edges lies). */
    uint32_t hud_scale_pct;
} VkxHookSwitches;
void vkx_hooks_default_switches(VkxHookSwitches* out);

/* Binds the rules of `groups` (comma-separated; null or empty: all) against the executable's file bytes (its stock
 * bytes), with `switches` (null: the defaults). Returns the number of rules, -1 when the bytes are not a PE image, or
 * (0.17) -2 when preset_fields does not parse (vkx_hooks_switches_error says why). Groups: stream, memory, graphics,
 * timing (0.17: their high frame-rate rules, placed with fps_limit above 30).
 * Valid until the next call. */
int32_t vkx_hooks_bind(const void* pe_file, uint64_t size, const char* groups, const VkxHookSwitches* switches);
/* 0.17: why the last vkx_hooks_bind returned -2 (empty otherwise). Valid until the next bind. */
const char* vkx_hooks_switches_error(void);
/* Rule i of the last bind. 0, or -1 out of range or for a short struct_size. */
int32_t vkx_hooks_site(uint32_t i, VkxHookSite* out);
/* After the host wrote rule i's writes into the image at image_base: tells its host function where its site, its
 * resume address and its targets are. 1 accepted, 0 refused (why says why; the run must not start), 2 nothing to tell,
 * -1 not bound. */
int32_t vkx_hooks_applied(uint32_t i, uint64_t image_base, uint64_t preferred_base, char* why, uint64_t why_len);
/* The code of write k of rule i when it is a stub, for an image at image_base (every abs64 filled in): its length, or
 * -1. Writes nothing when cap is smaller than the length. */
int64_t vkx_hooks_stub_code(uint32_t i, uint32_t k, uint64_t image_base, uint8_t* out, uint64_t cap);
/* 0.7: after every rule of the bind was written and told: the checks that span rules (pairs that place together or
 * not at all), and the addresses the memory side reads, for an image at image_base. 0, or -1 when the run must not
 * start (why says why). */
int32_t vkx_hooks_finish(uint64_t image_base, char* why, uint64_t why_len);
/* 0.9: the package DLL imports vkx wraps (Bink's video hooks; the FidelityFX loader's with the DLSS seam). For each
 * import of a package DLL the host offers the export it resolved, with the switches it will bind the rules with; a
 * non-zero return is the address to bind instead. */
uint64_t vkx_hooks_wrap_import(const char* module, const char* name, uint64_t real, const VkxHookSwitches* switches);
/* 0.15: XboxBvhBuilder.dll's imports are offered too and answered with the host's builder (native Vulkan acceleration
 * structures); the DLL's own builder never runs. The host's function for one builder export, or null. */
void* vkx_hooks_bvh_builder_export(const char* name);
/* After the imports are bound: 1 Bink wrapped, 0 nothing to wrap, -1 a wrapped DLL lacks an export its hooks need
 * or (0.15) a builder import the host does not serve
 * (why says which; the run must not start). */
int32_t vkx_hooks_imports_check(char* why, uint64_t why_len);
/* Points the hooks' events at the device's GPU memory side and the texture registry, and (memory group) the slot 2
 * heap's backing and the game's budgets at the card's. -1 before vkx_start. */
int32_t vkx_hooks_wire_sink(void);

/* 0.24: whether the window can show HDR10, for the title's XDisplayTryEnableHdrMode (the shared port's
 * query_display_hdr). supported: the surface offers an HDR10 (ST 2084) format and, with the Auto HDR mode, the
 * compositor says the window's screen has HDR on. The luminances are what the title tone maps to, in nits.
 * -1 before vkx_start or for a short struct_size. */
typedef struct VkxDisplayHdr {
    uint32_t struct_size; /* sizeof(VkxDisplayHdr), set by the caller */
    uint32_t supported;
    float min_nits, max_nits, max_full_frame_nits, paper_white_nits;
} VkxDisplayHdr;
int32_t vkx_display_hdr(VkxDisplayHdr* out);

/* 0.45: the title's photo mode (XAppCaptureTakeScreenshot). Writes the next presented frame (with the game's interface,
 * without vkx's own overlays) as a PNG at png_path, an absolute path whose folder exists, and waits up to timeout_ms
 * for it. An HDR10 picture is tone mapped to 8-bit sRGB with the display's paper white. 0 written (the file exists),
 * 1 no frame came in time (nothing is written later), -2 the frame could not be read back or written, -1 before
 * vkx_start or without a path. Blocks the calling thread; never call it from the window or present threads. */
int32_t vkx_screenshot_take(const char* png_path, uint32_t timeout_ms);

/* 0.46: the shader translator this build carries, "xlat-<version>-<digest of its sources>": the base of the
 * translation provider's identity, without the tags its settings add. The pipeline store's aliases change with it,
 * so a prebuild made by a build with another fingerprint leaves this build cold. Static; works before vkx_init. */
const char* vkx_translator_fingerprint(void);

/* 0.47: a page of the F10 settings menu that the host draws and drives (the single-player cheats). The menu calls
 * open(1) when the page is shown and open(0) when it is left or the menu closes; while it is shown, key(usage, down)
 * gets every key (HID usages) but the menu's own (F10, F9, Tab, Page Up/Down) and F11, and returns 0 once the host's
 * page has closed itself (the menu then closes too). The page's text is vkx_set_menu_text's. Once per run; 0, -1 for
 * a missing argument, -2 when a page is set already. Callbacks come on the window thread. */
typedef void (*VkxMenuPageOpen)(int32_t open);
typedef int32_t (*VkxMenuPageKey)(uint32_t usage, int32_t down);
int32_t vkx_menu_host_page(const char* title, VkxMenuPageOpen open, VkxMenuPageKey key);

/* 0.48: the F10 settings menu from a gamepad. vkx_menu_pad_key queues a key (HID usage, as the window's: F10 opens or
 * closes the menu, the arrows, Enter, Escape, Page Up/Down) for the window thread, which gives it to the menu as if
 * typed; it never reaches the game, whether the menu takes it or not. Any thread; 0 queued, -1 before the window's
 * events are up. vkx_menu_is_open: 1 while the menu is open (by the keyboard or a gamepad), else 0. Any thread. */
int32_t vkx_menu_pad_key(uint32_t usage, int32_t down, int32_t repeat);
int32_t vkx_menu_is_open(void);

/* 0.49: the hardware report: what the card offers and what vkx would choose on it (memory types and heaps, the frame
 * arena's layout, queue families and the queues vkx uses, the features it checks, its own card decisions), as
 * `key=value` lines. device_name: a part of the card's name (NATIV64_GPU), NULL or empty for the first discrete GPU;
 * the GFX_* queue settings in the environment apply as at vkx_start. Makes a temporary Vulkan instance and device,
 * no window. Writes at most out_len - 1 bytes and a NUL; returns the full length, or -1 when there is no Vulkan or no
 * such card (out then holds why). Static; works before vkx_init. */
int32_t vkx_hardware_report(const char* device_name, char* out, uint64_t out_len);

/* 0.52: lines of the host over the game (a script's message; newline between lines), on a small panel in the corner
 * across from the performance overlay's (top and bottom, left and right swapped), at every overlay level, clear of the
 * compile notice. They replace earlier lines and end after duration_ms; NULL, an empty text or 0 ms takes them away.
 * The text is UTF-8, copied during the call and cut after 12 lines or 2048 bytes; a panel larger than the picture is
 * not drawn. Any thread. */
void vkx_notice_show(const char* text, uint32_t duration_ms);

/* 0.53: typed text for the host's page of the F10 menu (vkx_menu_host_page). vkx_menu_host_text sets the callback
 * that gets the text of the window's text input: UTF-8 in the keyboard layout, also from an input method, at most
 * 256 bytes per call, on the window thread. The window's text input runs while the host asked for text with
 * vkx_menu_text_input(1) and the menu shows the host's page; vkx_menu_text_input(0) ends it. The page's key
 * callback still gets every key, the letters too. vkx_menu_host_text: once per run; 0, -1 without a callback, -2
 * when one is set already. vkx_menu_text_input: any thread. */
typedef void (*VkxMenuPageText)(const char* text, uint32_t bytes);
int32_t vkx_menu_host_text(VkxMenuPageText text);
void vkx_menu_text_input(int32_t on);

/* 0.54: a picture of the host over the game (a mod's window), under the performance overlay and the F10 menu. At each
 * present, on the presenting thread, vkx calls the provider with the output's size; it fills `out` and returns 1, or
 * returns 0 for no picture. The picture: width x height RGBA8 pixels, sRGB, straight alpha, rows top first,
 * width * 4 bytes each (rgba_len at least that), left where its alpha is 0. `placement` is its left, top, width and
 * height as fractions of the output (0, 0, 1, 1: all of it), scaled to whole pixels without filtering. A generation
 * the last call gave keeps the pixels uploaded then (the provider need not copy); a new one uploads them. The pixels
 * stay valid until the next call. NULL removes the provider. Any thread; returns 0. */
typedef struct VkxHostPicture {
    uint32_t width, height;
    uint64_t generation;
    const uint8_t* rgba;
    uint64_t rgba_len;
    float placement[4];
} VkxHostPicture;
typedef int32_t (*VkxHostPictureFn)(uint32_t output_width, uint32_t output_height, VkxHostPicture* out);
int32_t vkx_set_host_picture(VkxHostPictureFn provider);

/* 0.55: an interface of the host's over the game, drawn by vkx with Dear ImGui 1.91.6 on the card, over the host's
 * picture and under the performance overlay. At each present, on the presenting thread, vkx starts an ImGui frame for
 * the output's size and calls the frame callback, which draws through the table vkx_ui_bridge gives; the table's
 * functions work only inside that call (elsewhere they do nothing and return 0). NULL removes the callback; any
 * thread; returns 0.
 *
 * vkx_ui_bridge fills `out` up to `size` bytes (the table's layout is VISE's vise_luau_ui_bridge_v1, field for
 * field) and returns the bytes written. Colours are sRGB, straight alpha; positions are the output's pixels.
 * load_font takes a TrueType file, usable from the next frame.
 *
 * 0.58: vkx_ui_set_asset_root names the folder (absolute) pictures and fonts are found in, as VISE's scripts folder
 * (any thread; NULL or "" forgets it; returns 0, or -1 for a path that is not absolute). draw_image takes a PNG,
 * JPEG, BMP or GIF file (its first frame) by a path relative to that folder and inside it, at most 4096 pixels a
 * side, read once and kept (up to 32 pictures, 32 million pixels in all); it returns 1 when drawn. load_font takes
 * a path relative to that folder too, or an absolute one.
 *
 * 0.59: draw_lists (the table's last field, past vise_luau_ui_bridge_v1) draws triangles a caller laid out itself,
 * as a Dear ImGui of its own makes them: `vertices` (ImDrawVert's layout), 16-bit `indices`, and `cmds`, each
 * `index_count` indices from `first_index`, added to `vertex_offset`, with a canvas as its texture (create_canvas)
 * and a clip rectangle in the output's pixels. They are drawn over everything else the frame drew, in call order.
 * Returns 1, or 0 (nothing kept) outside a frame, for a canvas that does not exist, an index past the vertices or a
 * frame over 4 million vertices or indices in all.
 *
 * vkx_ui_event gives the interface the user's input (any thread; queued for the next frame): kind 1 the pointer at
 * (x, y) in the output's pixels, 2 a button (code 0 left, 1 right, 2 middle; down), 3 the wheel (x, y in notches),
 * 4 a key (code: its USB HID usage; down), 5 a typed character (code: a Unicode code point), 6 the window's focus
 * (down). vkx_ui_capture: what the last frame wanted, bit 0 the mouse, bit 1 the keyboard (ImGui's WantCapture*). */
typedef struct VkxUiVertex { /* ImDrawVert's layout */
    float x, y, u, v;
    uint32_t rgba; /* R, G, B, A bytes */
} VkxUiVertex;
typedef struct VkxUiDrawCmd {
    float clip[4]; /* left, top, right, bottom in the output's pixels */
    uint32_t canvas_id;
    uint32_t first_index, index_count;
    uint32_t vertex_offset;
} VkxUiDrawCmd;
typedef struct VkxUiBridge {
    uint32_t size;
    void* ctx;
    int (*begin_window)(void* ctx, const char* title, float x, float y, float w, float h, uint32_t flags);
    void (*end_window)(void* ctx);
    void (*text)(void* ctx, const char* text);
    int (*button)(void* ctx, const char* label);
    int (*checkbox)(void* ctx, const char* label, int* in_out_checked);
    int (*slider_float)(void* ctx, const char* label, float* in_out_val, float min_v, float max_v);
    int (*slider_int)(void* ctx, const char* label, int* in_out_val, int min_v, int max_v);
    void (*separator)(void* ctx);
    void (*same_line)(void* ctx);
    void (*push_color)(void* ctx, uint32_t target, float r, float g, float b, float a);
    void (*pop_color)(void* ctx, int count);
    void (*draw_rect)(void* ctx, float x, float y, float w, float h, float r, float g, float b, float a, float rounding);
    void (*draw_text)(void* ctx, float x, float y, const char* text, float r, float g, float b, float a);
    void (*draw_line)(void* ctx, float x1, float y1, float x2, float y2, float r, float g, float b, float a,
                      float thickness);
    int (*draw_image)(void* ctx, const char* path, float x, float y, float w, float h, float r, float g, float b,
                      float a);
    uint32_t (*load_font)(void* ctx, const char* path, float size_px);
    int (*push_font)(void* ctx, uint32_t font_id);
    void (*pop_font)(void* ctx);
    void (*measure_text)(void* ctx, const char* text, uint32_t font_id, float* out_w, float* out_h);
    void (*draw_text_ex)(void* ctx, float x, float y, const char* text, float r, float g, float b, float a,
                         uint32_t font_id);
    uint32_t (*create_canvas)(void* ctx, uint32_t width, uint32_t height);
    int (*update_canvas)(void* ctx, uint32_t canvas_id, const uint8_t* rgba, size_t byte_len, uint32_t stride_bytes);
    int (*draw_canvas)(void* ctx, uint32_t canvas_id, float x, float y, float w, float h, float r, float g, float b,
                       float a);
    void (*destroy_canvas)(void* ctx, uint32_t canvas_id);
    void (*get_viewport_size)(void* ctx, float* out_w, float* out_h);
    void (*push_clip_rect)(void* ctx, float x, float y, float w, float h);
    void (*pop_clip_rect)(void* ctx);
    void (*draw_rect_outline)(void* ctx, float x, float y, float w, float h, float r, float g, float b, float a,
                              float rounding, float thickness);
    int (*draw_lists)(void* ctx, const VkxUiVertex* vertices, uint32_t vertex_count, const uint16_t* indices,
                      uint32_t index_count, const VkxUiDrawCmd* cmds, uint32_t cmd_count);
} VkxUiBridge;
typedef struct VkxUiEvent {
    uint32_t kind;
    int32_t code;
    int32_t down;
    float x, y;
} VkxUiEvent;
typedef void (*VkxUiFrameFn)(void* user, uint32_t width, uint32_t height);
int32_t vkx_ui_set_frame(VkxUiFrameFn frame, void* user);
uint32_t vkx_ui_bridge(VkxUiBridge* out, uint32_t size);
int32_t vkx_ui_event(const VkxUiEvent* event);
int32_t vkx_ui_capture(void);
int32_t vkx_ui_set_asset_root(const char* dir);

#ifdef __cplusplus
}
#endif
