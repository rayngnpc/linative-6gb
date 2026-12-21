#include "texture_commit_hooks.h"

#include "diag/diag.h"
#include "game_events.h"
#include "gfx/d3d12_xs.h"
#include "gfx/textures/texture_commit_tracker.h"
#include "guest_grc_layout.h"

#include <cinttypes>
#include <cstdint>
#include <cstring>

extern "C" {
void host_tex_place_commit_stub();
void host_tex_create_commit_stub();
void host_tex_release_commit_stub();

uint64_t host_tex_place_commit_resume = 0;
uint64_t host_tex_place_view_fn = 0;
uint64_t host_tex_create_commit_resume = 0;
uint64_t host_tex_create_commit_fail = 0;
uint64_t host_tex_create_commit_no_srv = 0;
uint64_t host_tex_release_commit_resume = 0;
}

namespace host::app {

namespace {

// gfxResourceInit layout (read: 0x14193de10 grcTexture_CreateWithMemory).
constexpr size_t kInitSourceDataOff = 0x00;  // const void* source_data (linear init pixels)
constexpr size_t kInitBackingOff = 0x10;     // void* backing_or_resource
constexpr size_t kInitBackingSizeOff = 0x18; // uint64_t backing_size

// RAGE grcTexture bind_flags bits (read: 0x14193de10): 0x20 RTV, 0x40 DSV, 0x80 UAV.
constexpr uint16_t kBindFlagsGpuWriteMask = 0x00e0u;

inline uint64_t to_gpu_va(uint64_t va) noexcept {
    return va ? game_events_translate_cpu_to_gpu_arena_va(va) : 0;
}

inline bool read_texture_fields(uint64_t tex_ptr, host::gfx::textures::TextureCommitInput& out) noexcept {
    uint8_t hdr[guest_grc::kTextureHeaderSize]{};
    if (!tex_ptr || !safe_read_bytes(tex_ptr, hdr, sizeof(hdr)))
        return false;
    const uint32_t elem_count = guest_grc::read_unaligned<uint32_t>(hdr, guest_grc::kElementCountOff);
    const uint16_t stride_word = guest_grc::read_unaligned<uint16_t>(hdr, guest_grc::kElementStrideOff);
    out.tex_ptr = tex_ptr;
    out.bind_flags = guest_grc::read_unaligned<uint16_t>(hdr, guest_grc::kBindFlagsOff);
    out.resource_flags = guest_grc::read_unaligned<uint16_t>(hdr, guest_grc::kResourceFlagsOff);
    out.memory_va = guest_grc::read_unaligned<uint64_t>(hdr, guest_grc::kMemoryOff);
    out.d3d_resource = guest_grc::read_unaligned<uint64_t>(hdr, guest_grc::kD3dResourceOff);
    std::memcpy(&out.desc, hdr + guest_grc::kTexDescOff, sizeof(out.desc));

    const uint64_t raw_bytes = uint64_t(elem_count) * uint64_t(stride_word & guest_grc::kElementStrideMask);
    uint64_t res_gpu_va = 0;
    uint64_t res_bytes = 0;
    if (out.d3d_resource) {
        if (!host::gfx::try_query_resource_info(reinterpret_cast<const void*>(out.d3d_resource), res_gpu_va,
                                                res_bytes)) {
            DIAG(gpu_texture_commit_invalid_resource,
                 "tex=%#" PRIx64 " d3d_resource=%#" PRIx64 " mem=%#" PRIx64 " bind=%#x flags=%#x", tex_ptr,
                 out.d3d_resource, out.memory_va, unsigned(out.bind_flags), unsigned(out.resource_flags));
        }
    }
    const uint64_t mem_gpu_va = to_gpu_va(out.memory_va);
    out.gpu_va = res_gpu_va ? res_gpu_va : mem_gpu_va;
    out.bytes = res_bytes ? res_bytes : raw_bytes;
    return true;
}

} // namespace

extern "C" {

// H1: grcTexture_PlaceFromResource (0x14032514e), rsi = grcTexture*.
__attribute__((ms_abi)) void host_tex_commit_on_place(uint64_t tex_ptr) noexcept {
    host::gfx::textures::TextureCommitInput in{};
    if (!read_texture_fields(tex_ptr, in))
        return;
    in.origin = host::gfx::textures::CommitOrigin::Place;
    // Op-0 placed textures always carry loaded bytes in CPU-visible arena memory at [tex+0x18].
    in.cpu_va = in.memory_va;
    in.has_guest_pixels = (in.memory_va != 0 && (in.bind_flags & kBindFlagsGpuWriteMask) == 0);
    auto& tracker = host::gfx::textures::TextureCommitTracker::instance();
    tracker.on_texture_commit(in);
    if (in.has_guest_pixels && in.gpu_va != 0 && !host::gfx::is_bink_register_scope_active()) {
        if (const uint64_t marked = host::gfx::mark_committed_texture_stale_by_va(in.gpu_va))
            tracker.note_commit_stale_marked(marked);
    }
}

// H2: grcTexture_Create (0x14034c001, al != 0), rsi = grcTexture*, r13 = gfxResourceInit* (may be null), ebp =
// bind_flags.
__attribute__((ms_abi)) void host_tex_commit_on_create(uint64_t tex_ptr, uint64_t init_ptr,
                                                       uint32_t bind_flags_reg) noexcept {
    host::gfx::textures::TextureCommitInput in{};
    if (!read_texture_fields(tex_ptr, in))
        return;
    in.origin = host::gfx::textures::CommitOrigin::Create;
    if (bind_flags_reg != 0 && in.bind_flags == 0)
        in.bind_flags = static_cast<uint16_t>(bind_flags_reg);

    uint64_t init_source_data = 0;
    uint64_t init_backing = 0;
    uint64_t init_backing_size = 0;
    if (init_ptr) {
        guest_grc::safe_read_field(init_ptr + kInitSourceDataOff, init_source_data);
        guest_grc::safe_read_field(init_ptr + kInitBackingOff, init_backing);
        guest_grc::safe_read_field(init_ptr + kInitBackingSizeOff, init_backing_size);
    }
    if (!in.bytes && init_backing_size)
        in.bytes = init_backing_size;

    const bool owns_mem = (in.resource_flags & 4u) != 0;
    const bool is_gpu_target = (in.bind_flags & kBindFlagsGpuWriteMask) != 0;
    in.has_guest_pixels = !is_gpu_target && (owns_mem || init_source_data != 0 || init_backing != 0);

    // CPU-readable VA for --checking content hash: memory_va if present, else non-arena gpu_va (Slot-2 CPU-only /
    // Pool-0 HostHeap). Skip Bink planes (written asynchronously by Bink decode threads).
    const bool bink_scope = host::gfx::is_bink_register_scope_active();
    if (in.has_guest_pixels && !bink_scope) {
        if (in.memory_va) {
            in.cpu_va = in.memory_va;
        } else if (in.gpu_va && to_gpu_va(in.gpu_va) == in.gpu_va) {
            in.cpu_va = in.gpu_va;
        }
    }
    auto& tracker = host::gfx::textures::TextureCommitTracker::instance();
    tracker.on_texture_commit(in);
    if (in.has_guest_pixels && in.gpu_va != 0 && !bink_scope) {
        if (const uint64_t marked = host::gfx::mark_committed_texture_stale_by_va(in.gpu_va))
            tracker.note_commit_stale_marked(marked);
    }
}

// H4: grcTexture_ReleaseBacking (0x144fb0479), rsi = grcTexture*.
__attribute__((ms_abi)) void host_tex_commit_on_release(uint64_t tex_ptr) noexcept {
    host::gfx::textures::TextureCommitTracker::instance().on_texture_release(tex_ptr);
}

} // extern "C"

void* texture_place_commit_entry() {
    return reinterpret_cast<void*>(&host_tex_place_commit_stub);
}

void* texture_create_commit_entry() {
    return reinterpret_cast<void*>(&host_tex_create_commit_stub);
}

void* texture_release_commit_entry() {
    return reinterpret_cast<void*>(&host_tex_release_commit_stub);
}

bool texture_place_commit_on_applied(const PatchSite& p, std::string& err) {
    uint64_t view_fn = 0;
    if (!p.target("view_place_fn", view_fn, err))
        return false;
    host_tex_place_view_fn = view_fn;
    host_tex_place_commit_resume = p.resume;
    host::gfx::textures::TextureCommitTracker::instance().set_active(true);
    return true;
}

bool texture_create_commit_on_applied(const PatchSite& p, std::string& err) {
    uint64_t fail_target = 0;
    uint64_t no_srv_target = 0;
    if (!p.target("fail_target", fail_target, err) || !p.target("no_srv_target", no_srv_target, err))
        return false;
    host_tex_create_commit_fail = fail_target;
    host_tex_create_commit_no_srv = no_srv_target;
    host_tex_create_commit_resume = p.resume;
    host::gfx::textures::TextureCommitTracker::instance().set_active(true);
    return true;
}

bool texture_release_commit_on_applied(const PatchSite& p, std::string&) {
    host_tex_release_commit_resume = p.resume;
    host::gfx::textures::TextureCommitTracker::instance().set_active(true);
    return true;
}

void texture_commit_hooks_bind_for_test(const TextureCommitHooksTestBindings& b) noexcept {
    host_tex_place_commit_resume = b.place_resume;
    host_tex_place_view_fn = b.place_view_fn;
    host_tex_create_commit_resume = b.create_resume;
    host_tex_create_commit_fail = b.create_fail;
    host_tex_create_commit_no_srv = b.create_no_srv;
    host_tex_release_commit_resume = b.release_resume;
}

} // namespace host::app
