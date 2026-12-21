#include "rt_local_shadows_resolve.h"

#include "diag/diag.h"
#include "gfx/d3d12_xs.h"
#include "patch_site.h"
#include "player_hooks.h"

#include <atomic>
#include <cstdint>
#include <cstring>

extern "C" {
void rt_local_shadows_unpack_stub();
void rt_local_shadows_bind_stub();

uint64_t rt_local_shadows_enabled_ptr = 0;
uint64_t rt_local_shadows_trace_pairing_ptr = 0;
uint64_t rt_local_shadows_secondary_pass_ptr = 0;
uint64_t rt_local_shadows_denoise_format2a_ptr = 0;
uint64_t rt_local_shadows_crt_tls_index_ptr = 0;
uint64_t rt_local_shadows_bind_resume = 0;
}

namespace {

std::atomic<uint64_t> g_target_buffer_index_ptr{0};
std::atomic<uint64_t> g_banked_format3e_targets_ptr{0};
std::atomic<uint64_t> g_trace_resolve_format3e_target_ptr{0};
std::atomic<uint64_t> g_banked_format2a_targets_ptr{0};
std::atomic<uint64_t> g_denoise_format2a_target_ptr{0};
std::atomic<uint64_t> g_rt_resolve_target_ptr{0};
std::atomic<bool> g_unpack_fail_logged{false};
std::atomic<host::app::RtLocalShadowsUnpackTestSink> g_test_sink{nullptr};

} // namespace

extern "C" __attribute__((ms_abi, visibility("hidden"), used)) void
host_rt_local_shadows_unpack_dispatch(void* gfx_ctx) noexcept {
    if (auto sink = g_test_sink.load(std::memory_order_acquire)) {
        sink(gfx_ctx);
        return;
    }
    if (!gfx_ctx)
        return;

    const uint64_t idx_va = g_target_buffer_index_ptr.load(std::memory_order_acquire);
    const uint64_t banked_va = g_banked_format3e_targets_ptr.load(std::memory_order_acquire);
    const uint64_t resolve_va = g_trace_resolve_format3e_target_ptr.load(std::memory_order_acquire);
    if (!idx_va || !banked_va || !resolve_va)
        return;

    uint32_t idx = 0;
    std::memcpy(&idx, reinterpret_cast<const uint8_t*>(idx_va), sizeof(idx));
    if (idx >= 2u) {
        if (!g_unpack_fail_logged.exchange(true, std::memory_order_relaxed))
            DIAG(gpu_rt_local_shadow_unpack_failed, "reason=bad_buffer_index idx=%u", idx);
        return;
    }

    void* src_rt = nullptr;
    void* dst_rt = nullptr;
    std::memcpy(&src_rt, reinterpret_cast<const uint8_t*>(banked_va + uint64_t(idx) * sizeof(void*)), sizeof(src_rt));
    std::memcpy(&dst_rt, reinterpret_cast<const uint8_t*>(resolve_va), sizeof(dst_rt));
    host::gfx::Image* src_img = host::app::player_hooks_resolve_grc_rt_ptr_image(src_rt);
    host::gfx::Image* dst_img = host::app::player_hooks_resolve_grc_rt_ptr_image(dst_rt);
    if (!src_img || !dst_img) {
        if (!g_unpack_fail_logged.exchange(true, std::memory_order_relaxed)) {
            DIAG(gpu_rt_local_shadow_unpack_failed, "reason=null_image src_rt=%d dst_rt=%d src_img=%d dst_img=%d",
                 int(src_rt != nullptr), int(dst_rt != nullptr), int(src_img != nullptr), int(dst_img != nullptr));
        }
        return;
    }

    host::gfx::Image* prim_tm_img = nullptr;
    host::gfx::Image* sec_tm_img = nullptr;
    host::gfx::Image* sec_at_img = nullptr;
    const uint64_t sec_en_va = rt_local_shadows_secondary_pass_ptr;
    const bool sec_en = sec_en_va != 0 && ((*reinterpret_cast<const uint8_t*>(sec_en_va) & 1u) != 0u);
    if (sec_en) {
        const uint64_t b2a_va = g_banked_format2a_targets_ptr.load(std::memory_order_acquire);
        const uint64_t d2a_va = g_denoise_format2a_target_ptr.load(std::memory_order_acquire);
        const uint64_t rtr_va = g_rt_resolve_target_ptr.load(std::memory_order_acquire);
        if (b2a_va && d2a_va && rtr_va) {
            void* prim_tm_rt = nullptr;
            void* sec_tm_rt = nullptr;
            void* sec_at_rt = nullptr;
            std::memcpy(&prim_tm_rt, reinterpret_cast<const uint8_t*>(b2a_va + uint64_t(idx) * sizeof(void*)),
                        sizeof(prim_tm_rt));
            std::memcpy(&sec_tm_rt, reinterpret_cast<const uint8_t*>(d2a_va), sizeof(sec_tm_rt));
            std::memcpy(&sec_at_rt, reinterpret_cast<const uint8_t*>(rtr_va), sizeof(sec_at_rt));
            prim_tm_img = host::app::player_hooks_resolve_grc_rt_ptr_image(prim_tm_rt);
            sec_tm_img = host::app::player_hooks_resolve_grc_rt_ptr_image(sec_tm_rt);
            sec_at_img = host::app::player_hooks_resolve_grc_rt_ptr_image(sec_at_rt);
            if (!prim_tm_img || !sec_tm_img || !sec_at_img) {
                prim_tm_img = nullptr;
                sec_tm_img = nullptr;
                sec_at_img = nullptr;
            }
        }
    }

    void* cmd_list = host::app::player_hooks_ensure_open_cmd_list(gfx_ctx);
    if (!cmd_list) {
        if (!g_unpack_fail_logged.exchange(true, std::memory_order_relaxed))
            DIAG(gpu_rt_local_shadow_unpack_failed, "reason=null_cmd_list");
        return;
    }

    if (!host::gfx::record_rt_local_shadow_unpack(cmd_list, src_img, dst_img, prim_tm_img, sec_tm_img, sec_at_img)) {
        if (!g_unpack_fail_logged.exchange(true, std::memory_order_relaxed))
            DIAG(gpu_rt_local_shadow_unpack_failed, "reason=record_failed");
    }
}

namespace host::app {

void* rt_local_shadows_unpack_entry() {
    return reinterpret_cast<void*>(&rt_local_shadows_unpack_stub);
}

bool rt_local_shadows_on_unpack_applied(const PatchSite& p, std::string& err) {
    uint64_t idx_va = 0, banked_va = 0, resolve_va = 0, enabled_va = 0, pairing_va = 0, cmd_begin_fn = 0;
    uint64_t sec_en_va = 0, b2a_va = 0, d2a_va = 0, rtr_va = 0;
    if (!p.target("target_buffer_index", idx_va, err) || !p.target("banked_format3e_targets", banked_va, err) ||
        !p.target("trace_resolve_format3e_target", resolve_va, err) ||
        !p.target("rt_shadows_enabled", enabled_va, err) || !p.target("trace_pairing_enabled", pairing_va, err) ||
        !p.target("secondary_pass_enabled", sec_en_va, err) || !p.target("banked_format2a_targets", b2a_va, err) ||
        !p.target("denoise_format2a_target", d2a_va, err) || !p.target("rt_resolve_target", rtr_va, err) ||
        !p.target("cmd_ctx_begin", cmd_begin_fn, err)) {
        return false;
    }
    g_target_buffer_index_ptr.store(idx_va, std::memory_order_release);
    g_banked_format3e_targets_ptr.store(banked_va, std::memory_order_release);
    g_trace_resolve_format3e_target_ptr.store(resolve_va, std::memory_order_release);
    g_banked_format2a_targets_ptr.store(b2a_va, std::memory_order_release);
    g_denoise_format2a_target_ptr.store(d2a_va, std::memory_order_release);
    g_rt_resolve_target_ptr.store(rtr_va, std::memory_order_release);
    rt_local_shadows_enabled_ptr = enabled_va;
    rt_local_shadows_trace_pairing_ptr = pairing_va;
    rt_local_shadows_secondary_pass_ptr = sec_en_va;
    rt_local_shadows_denoise_format2a_ptr = d2a_va;
    player_hooks_set_cmd_ctx_begin_fn(cmd_begin_fn);
    g_unpack_fail_logged.store(false, std::memory_order_relaxed);
    return true;
}

void* rt_local_shadows_bind_entry() {
    return reinterpret_cast<void*>(&rt_local_shadows_bind_stub);
}

bool rt_local_shadows_on_bind_applied(const PatchSite& p, std::string& err) {
    uint64_t tls_idx_va = 0, enabled_va = 0, pairing_va = 0, sec_en_va = 0, d2a_va = 0;
    if (!p.target("crt_tls_index", tls_idx_va, err) || !p.target("rt_shadows_enabled", enabled_va, err) ||
        !p.target("trace_pairing_enabled", pairing_va, err) || !p.target("secondary_pass_enabled", sec_en_va, err) ||
        !p.target("denoise_format2a_target", d2a_va, err)) {
        return false;
    }
    rt_local_shadows_crt_tls_index_ptr = tls_idx_va;
    rt_local_shadows_enabled_ptr = enabled_va;
    rt_local_shadows_trace_pairing_ptr = pairing_va;
    rt_local_shadows_secondary_pass_ptr = sec_en_va;
    rt_local_shadows_denoise_format2a_ptr = d2a_va;
    rt_local_shadows_bind_resume = p.resume;
    return true;
}

void rt_local_shadows_set_unpack_test_sink(RtLocalShadowsUnpackTestSink sink) noexcept {
    g_test_sink.store(sink, std::memory_order_release);
}

} // namespace host::app
