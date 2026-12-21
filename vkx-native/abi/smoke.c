/* Links libvkx.a like nativ64 does and checks the C ABI: version and lifecycle (0.1), the memory manager (0.2). It
 * calls the xmem imports the way the title does (Microsoft x64 convention, arguments as the title passes them) from
 * a thread whose %gs base is a fake TEB, as nativ64's title threads have. Prints one PASS or FAIL line per check;
 * exits 0 when every check passed. No device, no title code. */
#include "vkx.h"
#include "build_stamp.h"

#include <asm/prctl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

#define MS __attribute__((ms_abi))
typedef void* (MS *VirtualAllocFn)(void*, uint64_t, uint32_t, uint64_t, uint32_t);
typedef int32_t (MS *AllocPhysFn)(uint64_t, uint64_t*, uint64_t*);
typedef int32_t (MS *FreePhysFn)(uint64_t, const uint64_t*);
typedef void* (MS *MapPhysFn)(void*, uint64_t, const uint64_t*);
typedef void* (MS *AllocFn)(uint64_t, uint64_t);
typedef void (MS *FreeFn)(void*, uint64_t);
typedef int32_t (MS *ConfigureFn)(void*);

static int failures;
static void check(const char* name, int ok) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok)
        ++failures;
}

static uint32_t last_error;
static void set_last_error(uint32_t code) { last_error = code; }
static void describe(uint64_t address, char* buf, size_t len) { snprintf(buf, len, "smoke+%#llx", (unsigned long long)address); }

/* The title's __XMemAllocationHooks__ stand-in: counts calls and hands out malloc memory. */
static int hook_allocs, hook_frees;
static MS void* hook_alloc(uint64_t size, uint64_t attributes) { (void)attributes; ++hook_allocs; return malloc(size); }
static MS void hook_free(void* p, uint64_t attributes) { (void)attributes; ++hook_frees; free(p); }
static void* hook_table[3] = {(void*)hook_alloc, (void*)hook_free, 0};

static uint64_t fake_teb[64];
static void set_gs(uint64_t base) { syscall(SYS_arch_prctl, ARCH_SET_GS, (unsigned long)base); }

#define PAGE 0x10000ull


int main(void) {
    check("abi_major", vkx_abi_version() >> 16 == VKX_ABI_MAJOR);
    check("abi_minor_13", (vkx_abi_version() & 0xffff) >= 13);
    check("no_translator_line_before_start", vkx_translator_line() == 0);
    /* 0.53: the host's typed text needs a callback; asking for text before any page is harmless. */
    check("menu_host_text_needs_callback", vkx_menu_host_text(0) == -1);
    vkx_menu_text_input(1);
    vkx_menu_text_input(0);
    {
        const char* fp = vkx_translator_fingerprint();
        const char* dash = fp ? strrchr(fp, '-') : 0;
        check("translator_fingerprint_before_init",
              fp && strncmp(fp, "xlat-", 5) == 0 && dash && strcmp(dash + 1, HOST_TRANSLATOR_DIGEST_STR) == 0);
    }
    check("no_prebuild_before_start", vkx_prebuild_compute("x", 1, 0, 0) == -1);
    check("no_photo_before_start", vkx_screenshot_take("/tmp/vkx-smoke-photo.png", 10) == -1);
    check("no_photo_without_path", vkx_screenshot_take(0, 10) == -1 && vkx_screenshot_take("", 10) == -1);
    check("hud_storage_refuses_short", vkx_hud_storage(&(VkxHudStorage){sizeof(uint32_t)}) == -1);
    check("hud_storage", vkx_hud_storage(&(VkxHudStorage){.struct_size = sizeof(VkxHudStorage), .file_bytes = 1}) == 0);
    check("start_refused_before_init", vkx_mem_start(&(VkxMemConfig){sizeof(VkxMemConfig), "stock", 0}) == -2);

    /* A 0.1 caller: three fields. */
    VkxHostCallbacks old_host = {(uint32_t)(sizeof(uint32_t) + 2 * sizeof(void*)), set_last_error, 0, 0, 0};
    old_host.struct_size = (uint32_t)__builtin_offsetof(VkxHostCallbacks, adopt_thread);
    check("init_with_0_1_callbacks", vkx_init(&old_host) == 0);
    vkx_shutdown();
    VkxHostCallbacks host = {sizeof host, set_last_error, 0, 0, describe};
    check("init_refuses_short_struct", vkx_init(&(VkxHostCallbacks){4, set_last_error, 0, 0, 0}) == -1);
    check("init", vkx_init(&host) == 0);
    printf("# %s\n", vkx_build_info());

    check("no_exports_before_start", vkx_lookup_export("xmem.dll", "XMemAlloc") == 0);
    check("start_refuses_bad_budget", vkx_mem_start(&(VkxMemConfig){sizeof(VkxMemConfig), "12abc", 0}) == -1);
    check("start_refuses_short_config", vkx_mem_start(&(VkxMemConfig){4, "stock", 0}) == -1);
    check("start", vkx_mem_start(&(VkxMemConfig){sizeof(VkxMemConfig), "stock", 0}) == 0);
    check("started", vkx_mem_started() == 1);
    check("start_again_is_a_no_op", vkx_mem_start(&(VkxMemConfig){sizeof(VkxMemConfig), "auto", 0}) == 0);

    static const char* const names[] = {"XMemAlloc", "XMemAllocDefault", "XMemAllocatePhysicalPages", "XMemFree",
                                        "XMemFreeDefault", "XMemFreePhysicalPages", "XMemGetWorkingSetStatistics",
                                        "XMemIsToolsMemAvailable", "XMemMapPhysicalPages",
                                        "XMemMapPhysicalPagesScatter", "XMemTransferMemory", "XMemVirtualAlloc",
                                        "XMemVirtualQuery"};
    int all = 1;
    for (size_t i = 0; i < sizeof names / sizeof *names; ++i)
        all &= vkx_lookup_export("xmem.dll", names[i]) != 0;
    check("thirteen_xmem_exports", all);
    check("lookup_ignores_case_and_extension", vkx_lookup_export("XMEM", "XMemAlloc") == vkx_lookup_export("xmem.dll", "XMemAlloc"));
    check("configure_virtual_memory_export", vkx_lookup_export("d3d12_xs.dll", "D3D12ConfigureVirtualMemoryX") != 0);
    check("graphics_exports", vkx_lookup_export("d3d12_xs.dll", "D3D12XboxCreateDevice") != 0 &&
                                  vkx_lookup_export("D3D12_XS", "D3D12SerializeVersionedRootSignature") != 0 &&
                                  vkx_lookup_export("d3d12_xs.dll", "D3D12CreateRootSignatureDeserializer") != 0 &&
                                  vkx_lookup_export("xg_xs.dll", "XGCreateTextureComputer") != 0 &&
                                  vkx_lookup_export("XG_XS.DLL", "XGSuggestSwizzleMode") != 0);
    check("no_unknown_d3d12_exports", vkx_lookup_export("d3d12_xs.dll", "D3D12CreateDevice") == 0);
    check("start_refuses_bad_config", vkx_start(&(VkxStartConfig){4}) == -1 &&
                                          vkx_start(&(VkxStartConfig){.struct_size = sizeof(VkxStartConfig),
                                                                      .window_mode = 9}) == -1);
    VkxStartConfig anr = {.struct_size = offsetof(VkxStartConfig, anr_worker), .fsr = 3,
                          .fsr_scale = 0.5f, .motion_fg = 5, .anr_generated = 1};
    check("anr_requires_0_40_tail", vkx_start(&anr) == -1);
    anr.struct_size = sizeof anr;
    check("anr_requires_worker", vkx_start(&anr) == -1);
    check("not_started", vkx_started() == 0);
    VkxDeviceInfo no_dev = {sizeof no_dev};
    check("no_device_info_before_start", vkx_device_info(&no_dev) == -1);
    vkx_stop(); /* safe without a start */
    check("unknown_name", vkx_lookup_export("xmem.dll", "XMemNoSuchThing") == 0);

    VkxMemStats st0 = {sizeof st0};
    check("stats", vkx_mem_stats(&st0) == 0 && st0.title_budget_bytes == 0x360000000ull);
    VkxMemStats short_stats = {4};
    check("stats_refuse_short_struct", vkx_mem_stats(&short_stats) == -1);

    VirtualAllocFn valloc = (VirtualAllocFn)vkx_lookup_export("xmem.dll", "XMemVirtualAlloc");
    AllocPhysFn aphys = (AllocPhysFn)vkx_lookup_export("xmem.dll", "XMemAllocatePhysicalPages");
    FreePhysFn fphys = (FreePhysFn)vkx_lookup_export("xmem.dll", "XMemFreePhysicalPages");
    MapPhysFn mphys = (MapPhysFn)vkx_lookup_export("xmem.dll", "XMemMapPhysicalPages");
    AllocFn xalloc = (AllocFn)vkx_lookup_export("xmem.dll", "XMemAlloc");
    FreeFn xfree = (FreeFn)vkx_lookup_export("xmem.dll", "XMemFree");
    ConfigureFn configure = (ConfigureFn)vkx_lookup_export("d3d12_xs.dll", "D3D12ConfigureVirtualMemoryX");

    uint32_t vmcfg[8] = {0, 4, 0, 0, 0, 0, 0, 0};
    check("configure_virtual_memory", configure(vmcfg) == 0);

    /* A CPU-only committed block (the boot heap's arguments). */
    uint8_t* boot = valloc(0, 0x1400000, 0x20403000, 0x181, 0x4);
    check("commit_cpu_block", boot != 0 && ((uint64_t)boot % PAGE) == 0);
    check("cpu_block_in_cpu_window", (uint64_t)boot >= 0x10000000000ull && (uint64_t)boot < 0x20000000000ull);
    check("owns_block", vkx_mem_owns((uint64_t)boot) == 1);
    boot[0x13ffff8] = 0x5a;
    check("block_zeroed_and_writable", boot[0] == 0 && boot[0x13ffff8] == 0x5a);
    check("block_has_a_frame", vkx_mem_frame_at((uint64_t)boot) != 0);

    /* kernel32's VirtualQuery forward. */
    VkxMemQuery q;
    memset(&q, 0xcc, sizeof q);
    check("query_committed", vkx_mem_virtual_query((uint64_t)boot + PAGE + 5, &q) == VKX_MEM_OK &&
                                 q.base_address == (uint64_t)boot + PAGE && q.allocation_base == (uint64_t)boot &&
                                 q.state == 0x1000 && q.protect == 0x4 && q.type == 0x20000 &&
                                 q.region_size == 0x1400000 - PAGE && (q.xmem_flags & 0xffffffff) == 0x181);
    check("query_free_in_window", vkx_mem_virtual_query(0x1ff00000000ull, &q) == VKX_MEM_OK && q.state == 0x10000 &&
                                      q.base_address == 0x1ff00000000ull && q.region_size != 0);
    void* outside = malloc(16);
    check("query_not_ours", vkx_mem_virtual_query((uint64_t)outside, &q) == VKX_MEM_NOT_OURS);
    free(outside);

    /* kernel32's forwards. */
    uint32_t old = 0;
    check("protect_forwarded", vkx_mem_virtual_protect((uint64_t)boot, PAGE, 0x02, &old) == VKX_MEM_OK && old == 0x4);
    check("protect_back", vkx_mem_virtual_protect((uint64_t)boot, PAGE, 0x04, &old) == VKX_MEM_OK && old == 0x2);
    boot[8] = 1;
    check("writable_again", boot[8] == 1);
    void* heap = malloc(64);
    check("not_ours", vkx_mem_owns((uint64_t)heap) == 0 &&
                          vkx_mem_virtual_free((uint64_t)heap, 0, 0x8000) == VKX_MEM_NOT_OURS &&
                          vkx_mem_virtual_protect((uint64_t)heap, 64, 4, &old) == VKX_MEM_NOT_OURS);
    free(heap);

    /* Physical pages shown at two addresses: the shared pool's arguments. */
    uint8_t* view_a = valloc(0, 4 * PAGE, 0x20402000, 0x21, 0x4);
    uint8_t* view_b = valloc(0, 4 * PAGE, 0x20402000, 0x21, 0x4);
    uint64_t frames[4] = {0}, n = 4;
    check("reserve_two_views", view_a && view_b && view_a != view_b);
    check("allocate_physical_pages", aphys(0x180, &n, frames) != 0 && n == 4 && frames[0] != 0 && (frames[0] & 0xf) == 0);
    check("map_view_a", mphys(view_a, 4, frames) == view_a);
    check("map_view_b", mphys(view_b, 4, frames) == view_b);
    view_a[3 * PAGE + 16] = 0x77;
    check("one_frame_two_addresses", view_b[3 * PAGE + 16] == 0x77);
    check("frame_at_matches", vkx_mem_frame_at((uint64_t)view_a + PAGE) == frames[1] &&
                                  vkx_mem_frame_at((uint64_t)view_b + PAGE) == frames[1]);
    check("unmap_views", mphys(view_a, 4, 0) == view_a && mphys(view_b, 4, 0) == view_b);
    /* The storage bridge before any device: pins and the frame file's host view. */
    {
        VkxStreamTag tag = {0};
        tag.texture_ptr = 0x1234;
        tag.layout_index = 7;
        VkxStreamTag got;
        check("storage_no_tag_at_first", vkx_storage_thread_tag(&got) == 0);
        vkx_storage_set_thread_tag(&tag);
        check("storage_thread_tag", vkx_storage_thread_tag(&got) == 1 && got.texture_ptr == 0x1234 &&
                                        got.layout_index == 7);
        vkx_storage_set_thread_tag(0);
        check("storage_tag_cleared", vkx_storage_thread_tag(&got) == 0);
        check("map_view_a_again", mphys(view_a, 4, frames) == view_a);
        static uint8_t payload[PAGE + 100];
        for (size_t i = 0; i < sizeof payload; ++i)
            payload[i] = (uint8_t)(i * 7 + 1);
        /* PAGE + 100 bytes from offset 0x8000: frames 1 and 2 of the view. */
        check("storage_write_pages", vkx_storage_write_pages(frames + 1, 2, 0x8000, payload, sizeof payload, &tag) ==
                                         VKX_STORAGE_OK);
        check("storage_bytes_land", memcmp(view_a + PAGE + 0x8000, payload, sizeof payload) == 0 &&
                                        view_a[PAGE + 0x7fff] == 0 && view_a[PAGE + 0x8000 + sizeof payload] == 0);
        uint64_t bad[2] = {frames[0], 0x123450};
        check("storage_bad_frame", vkx_storage_write_pages(bad, 2, 0, payload, PAGE + 1, 0) == VKX_STORAGE_BAD_FRAME);
        check("storage_bad_span", vkx_storage_write_pages(frames, 1, 0, payload, PAGE + 1, 0) == VKX_STORAGE_BAD_SPAN &&
                                      vkx_storage_write_pages(frames, 1, (uint32_t)PAGE, payload, 1, 0) ==
                                          VKX_STORAGE_BAD_SPAN);
        check("storage_no_host_write_without_device", vkx_storage_host_write_begin((uint64_t)view_a, 64) == 0);
        vkx_storage_host_write_end(0, 1);
        VkxStorageCompletion c = {sizeof c, &tag, "x/y.ttpf", 0, 4, 0, frames, 1, 0, 0};
        vkx_storage_completed(&c);
        c.tag = 0;
        vkx_storage_completed(&c);
        VkxStorageStats st = {sizeof st};
        check("storage_stats", vkx_storage_stats(&st) == 0 && st.page_writes == 1 && st.pages_written == 2 &&
                                   st.bytes_written == sizeof payload && st.tagged_writes == 1 &&
                                   st.lease_failures == 1 && st.via_gpu_memory == 0 && st.completions == 2 &&
                                   st.tagged_completions == 1);
        check("unmap_view_a_again", mphys(view_a, 4, 0) == view_a);
    }
    check("free_physical_pages", fphys(4, frames) != 0);

    VkxMemStats st1 = {sizeof st1};
    vkx_mem_stats(&st1);
    check("stats_count_regions", st1.regions >= st0.regions + 3 && st1.title_used_bytes > st0.title_used_bytes);

    check("query_reserved_view", vkx_mem_virtual_query((uint64_t)view_a, &q) == VKX_MEM_OK && q.state == 0x2000 &&
                                     q.allocation_base == (uint64_t)view_a && q.region_size == 4 * PAGE);

    /* VirtualFree forwarding releases. */
    check("release_forwarded", vkx_mem_virtual_free((uint64_t)view_a, 0, 0x8000) == VKX_MEM_OK &&
                                   vkx_mem_virtual_free((uint64_t)view_b, 0, 0x8000) == VKX_MEM_OK &&
                                   vkx_mem_virtual_free((uint64_t)boot, 0, 0x8000) == VKX_MEM_OK);
    last_error = 0;
    check("double_release_fails_with_last_error",
          vkx_mem_virtual_free((uint64_t)boot, 0, 0x8000) == VKX_MEM_FAILED && last_error != 0);
    VkxMemStats st2 = {sizeof st2};
    vkx_mem_stats(&st2);
    check("stats_after_release", st2.regions == st0.regions && st2.title_used_bytes == st0.title_used_bytes);

    /* XMemAlloc without hooks: the default allocator, no title code. */
    void* d = xalloc(0x1000, 0);
    check("xmemalloc_default", d != 0 && vkx_mem_owns((uint64_t)d) == 1);
    xfree(d, 0);

    /* XMemAlloc through the title's hooks: title code, so the calling thread needs a TEB in %gs. */
    set_gs((uint64_t)fake_teb);
    vkx_mem_set_allocation_hooks(hook_table);
    void* h = xalloc(48, 0);
    xfree(h, 0);
    vkx_mem_set_allocation_hooks(0);
    set_gs(0);
    check("xmemalloc_through_title_hooks", h != 0 && hook_allocs == 1 && hook_frees == 1);

    vkx_shutdown();
    printf("%s: %d failed\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
