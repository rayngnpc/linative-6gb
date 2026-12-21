#include "texture_readback_hooks.h"

#include "diag/diag.h"
#include "gfx/d3d12_xs.h"
#include "guest_grc_layout.h"
#include "guest_hook.h"

#include <atomic>
#include <cinttypes>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_set>

extern "C" {
void texture_readback_copy_stub();
void texture_readback_detile_stub();
void texture_readback_jpeg_stub();
void texture_readback_png_stub();
void texture_readback_destroy_stub();

uint64_t texture_readback_copy_stock_resume = 0;
uint64_t texture_readback_detile_resume = 0;
uint64_t texture_readback_jpeg_resume = 0;
uint64_t texture_readback_png_resume = 0;
uint64_t texture_readback_destroy_resume = 0;
uint64_t texture_readback_destroy_vtable = 0;
}

namespace host::app {

namespace {

// gfxTextureReadback struct offsets (native/names/structs.toml, read: 0x140979650, 0x1409799e0, 0x140979d80).
constexpr size_t kRbSampleDataOff = 0x18; // void* sample_data
constexpr size_t kRbByteSizeOff = 0x24;   // uint32_t byte_size
constexpr size_t kRbTextureOff = 0x30;    // grcTexture* texture
constexpr size_t kRbMipOff = 0x40;        // uint32_t mip (low 32 bits of mip_and_slice)

// gfxContext -> gfxCommandContext offset (read: 0x1409796a2: lea rax, [rcx + 0x12780]).
constexpr size_t kGfxCtxCmdCtxOff = 0x12780;

using RecordFn = void* (*)(void*, uint64_t, void*, uint64_t, uint64_t, uint32_t, uint64_t);
using WaitFn = bool (*)(uint64_t);
using ReleaseFn = void (*)(uint64_t);
using CmdCtxBeginFn = void(__attribute__((ms_abi)) *)(uint64_t);

std::atomic<uint64_t> g_cmd_ctx_begin_fn{0};
std::atomic<RecordFn> g_record_override{nullptr};
std::atomic<WaitFn> g_wait_override{nullptr};
std::atomic<ReleaseFn> g_release_override{nullptr};

std::mutex g_failed_mu;
std::unordered_set<uint64_t> g_failed_records;

void mark_record_failed(uint64_t rb_addr, const char* why, uint64_t tex_addr, uint64_t cmd_list_addr,
                        uint64_t d3d_res_addr, uint64_t backing_va, uint32_t byte_size, uint32_t mip) noexcept {
    // Never leave the raw GPU RT backing pointer in rb->sample_data (+0x18) when host readback recording fails.
    const uint64_t null_ptr = 0;
    std::memcpy(reinterpret_cast<void*>(rb_addr + kRbSampleDataOff), &null_ptr, sizeof(null_ptr));
    {
        std::lock_guard<std::mutex> lk(g_failed_mu);
        g_failed_records.insert(rb_addr);
    }
    DIAG(gpu_texture_readback_fallback,
         "kind=record_failed why=%s rb=0x%" PRIx64 " tex=0x%" PRIx64 " cmd_list=0x%" PRIx64 " res=0x%" PRIx64
         " va=0x%" PRIx64 " bytes=%u mip=%u",
         why, rb_addr, tex_addr, cmd_list_addr, d3d_res_addr, backing_va, byte_size, mip);
}

void clear_record_failed(uint64_t rb_addr) noexcept {
    std::lock_guard<std::mutex> lk(g_failed_mu);
    g_failed_records.erase(rb_addr);
}

bool is_record_failed(uint64_t rb_addr) noexcept {
    std::lock_guard<std::mutex> lk(g_failed_mu);
    return g_failed_records.find(rb_addr) != g_failed_records.end();
}

} // namespace

extern "C" {

__attribute__((ms_abi)) void texture_readback_on_raw_copy(uint64_t gfx_ctx, uint64_t rb_addr) noexcept {
    if (!rb_addr)
        return;
    if (!gfx_ctx) {
        mark_record_failed(rb_addr, "null_ctx", 0, 0, 0, 0, 0, 0);
        return;
    }

    uint64_t tex_addr = 0;
    uint32_t byte_size = 0;
    uint32_t mip = 0;
    if (!guest_grc::safe_read_field(rb_addr + kRbTextureOff, tex_addr) || !tex_addr) {
        mark_record_failed(rb_addr, "null_tex", tex_addr, 0, 0, 0, 0, 0);
        return;
    }
    guest_grc::safe_read_field(rb_addr + kRbByteSizeOff, byte_size);
    guest_grc::safe_read_field(rb_addr + kRbMipOff, mip);

    uint64_t cmd_list_addr = 0;
    guest_grc::safe_read_field(gfx_ctx + guest_grc::kGfxCtxCmdListOff, cmd_list_addr);
    if (!cmd_list_addr) {
        if (const uint64_t begin_fn = g_cmd_ctx_begin_fn.load(std::memory_order_acquire)) {
            reinterpret_cast<CmdCtxBeginFn>(begin_fn)(gfx_ctx + kGfxCtxCmdCtxOff);
            guest_grc::safe_read_field(gfx_ctx + guest_grc::kGfxCtxCmdListOff, cmd_list_addr);
        }
    }
    if (!cmd_list_addr) {
        mark_record_failed(rb_addr, "null_cmd_list", tex_addr, 0, 0, 0, byte_size, mip);
        return;
    }

    uint64_t d3d_res_addr = 0;
    uint64_t backing_va = 0;
    guest_grc::safe_read_field(tex_addr + guest_grc::kD3dResourceOff, d3d_res_addr);
    guest_grc::safe_read_field(tex_addr + guest_grc::kMemoryOff, backing_va);
    if (!d3d_res_addr && !backing_va) {
        mark_record_failed(rb_addr, "null_resource", tex_addr, cmd_list_addr, 0, 0, byte_size, mip);
        return;
    }

    const uint64_t caller = reinterpret_cast<uint64_t>(__builtin_return_address(0));
    const RecordFn record = g_record_override.load(std::memory_order_acquire);
    bool cpu_authoritative = false;
    void* const cached_buf =
        record ? record(reinterpret_cast<void*>(cmd_list_addr), rb_addr, reinterpret_cast<void*>(d3d_res_addr),
                        backing_va, byte_size, mip, caller)
               : host::gfx::record_raw_texture_readback(reinterpret_cast<void*>(cmd_list_addr), rb_addr,
                                                        reinterpret_cast<void*>(d3d_res_addr), backing_va, byte_size,
                                                        mip, caller, &cpu_authoritative);
    if (!cached_buf) {
        if (cpu_authoritative) {
            // Static CPU-resident streamed disk texture (e.g. BC7 wind field): guest CPU bytes at rb->sample_data are
            // already authoritative, so leave rb->sample_data untouched and do not fail the readback.
            clear_record_failed(rb_addr);
            return;
        }
        mark_record_failed(rb_addr, "record_returned_null", tex_addr, cmd_list_addr, d3d_res_addr, backing_va,
                           byte_size, mip);
        return;
    }
    clear_record_failed(rb_addr);
    // Redirect rb->sample_data (+0x18) to the host-owned cached CPU buffer. Leave rb->cpu_buffer (+0x50) NULL
    // and rb->owns_linear_data (+0x49) false so guest destructors never pass this host pointer to
    // sysMemAllocator_FreeThunk; lifetime is managed by TextureReadbackRegistry + ~gfxTextureReadback.
    const uint64_t ptr_val = reinterpret_cast<uint64_t>(cached_buf);
    std::memcpy(reinterpret_cast<void*>(rb_addr + kRbSampleDataOff), &ptr_val, sizeof(ptr_val));
}

__attribute__((ms_abi)) uint32_t texture_readback_on_wait_ready(uint64_t rb_addr) noexcept {
    if (!rb_addr)
        return 1u;
    if (is_record_failed(rb_addr))
        return 0u;
    const WaitFn wait = g_wait_override.load(std::memory_order_acquire);
    const bool ready = wait ? wait(rb_addr) : host::gfx::wait_raw_texture_readback(rb_addr);
    if (!ready) {
        DIAG(gpu_texture_readback_fallback, "kind=wait_failed rb=0x%" PRIx64, rb_addr);
        return 0u;
    }
    return 1u;
}

__attribute__((ms_abi)) void texture_readback_on_destroy(uint64_t rb_addr) noexcept {
    if (!rb_addr)
        return;
    clear_record_failed(rb_addr);
    if (const ReleaseFn rel = g_release_override.load(std::memory_order_acquire))
        rel(rb_addr);
    else
        host::gfx::release_raw_texture_readback(rb_addr);
}

} // extern "C"

void* texture_readback_copy_entry() noexcept {
    return reinterpret_cast<void*>(&texture_readback_copy_stub);
}
void* texture_readback_detile_entry() noexcept {
    return reinterpret_cast<void*>(&texture_readback_detile_stub);
}
void* texture_readback_jpeg_entry() noexcept {
    return reinterpret_cast<void*>(&texture_readback_jpeg_stub);
}
void* texture_readback_png_entry() noexcept {
    return reinterpret_cast<void*>(&texture_readback_png_stub);
}
void* texture_readback_destroy_entry() noexcept {
    return reinterpret_cast<void*>(&texture_readback_destroy_stub);
}

bool texture_readback_on_copy_applied(const PatchSite& p, std::string& err) {
    uint64_t stock_resume = 0;
    uint64_t begin_fn = 0;
    if (!p.target("stock_resume", stock_resume, err) || !p.target("cmd_ctx_begin", begin_fn, err))
        return false;
    guest_hook_configure();
    texture_readback_copy_stock_resume = stock_resume;
    g_cmd_ctx_begin_fn.store(begin_fn, std::memory_order_release);
    return true;
}

bool texture_readback_on_detile_applied(const PatchSite& p, std::string&) {
    guest_hook_configure();
    texture_readback_detile_resume = p.resume;
    return true;
}

bool texture_readback_on_jpeg_applied(const PatchSite& p, std::string&) {
    guest_hook_configure();
    texture_readback_jpeg_resume = p.resume;
    return true;
}

bool texture_readback_on_png_applied(const PatchSite& p, std::string&) {
    guest_hook_configure();
    texture_readback_png_resume = p.resume;
    return true;
}

bool texture_readback_on_destroy_applied(const PatchSite& p, std::string& err) {
    uint64_t base_vt = 0;
    if (!p.target("base_vtable", base_vt, err))
        return false;
    guest_hook_configure();
    texture_readback_destroy_vtable = base_vt;
    texture_readback_destroy_resume = p.resume;
    return true;
}

void texture_readback_hooks_bind_for_test(const TextureReadbackHooksTestBindings& b) noexcept {
    guest_hook_configure();
    {
        std::lock_guard<std::mutex> lk(g_failed_mu);
        g_failed_records.clear();
    }
    texture_readback_copy_stock_resume = b.copy_stock_resume;
    g_cmd_ctx_begin_fn.store(b.cmd_ctx_begin_fn, std::memory_order_release);
    texture_readback_detile_resume = b.detile_resume;
    texture_readback_jpeg_resume = b.jpeg_resume;
    texture_readback_png_resume = b.png_resume;
    texture_readback_destroy_resume = b.destroy_resume;
    texture_readback_destroy_vtable = b.destroy_vtable;
    g_record_override.store(b.record_fn, std::memory_order_release);
    g_wait_override.store(b.wait_fn, std::memory_order_release);
    g_release_override.store(b.release_fn, std::memory_order_release);
}

} // namespace host::app
