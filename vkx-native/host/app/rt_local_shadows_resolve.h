#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace host::app {

struct PatchSite;

// Host hooks for graphics.rt-local-shadows-unpack (CShadowMask_Denoise 0x14142bf50) and
// graphics.rt-local-shadows-bind (CShadowMask_BindGlobalResources 0x1450d09ad).
//
// When rtLocalShadows != Low (g_CRtShadows_Enabled != 0 && g_CShadowMask_TracePairingEnabled == 0),
// CS_DenoiseShadowMaskPoissonDisc (#23577) packs 6-bit sqrt(shadow) + 2-bit penumbra into
// g_CShadowMask_BankedFormat3ETargets[idx] (preserving temporal history for next frame's
// CS_TraceShadowRays_*), while all 240 TL_PS_* consumers read t232 as 8-bit linear (byte / 255.0).
// The unpack hook dispatches a host compute pass into the otherwise dead TraceResolveFormat3ETarget
// and the bind hook routes t232 to that unpacked 8-bit linear target.
void* rt_local_shadows_unpack_entry();
bool rt_local_shadows_on_unpack_applied(const PatchSite& p, std::string& err);

void* rt_local_shadows_bind_entry();
bool rt_local_shadows_on_bind_applied(const PatchSite& p, std::string& err);

// Fixes the missing 1/9 normalization after the 9-tap intra-wave box filter in the publisher's shipped-off
// CS_DenoiseShadowMaskPoissonDisc (#23577, hash 0xdd786c3205aaefaf) and
// CS_DenoiseShadowMaskPoissonDiscPacked (#23580, hash 0x1fc87dde046a5a3b), where summing 9 lanes in
// [0, 1] into [0, 9] without multiplying by 1/9 overflows the 6-bit sqrt(shadow) encoding (0..189)
// into bits 6..7 and causes 3-band modulo-64 wrapping on soft penumbras (filter_radius > 10.0).
// Returns true when `words` was patched in place.
bool patch_rt_local_shadow_denoise_div9_spirv(uint64_t stage_hash, std::vector<uint32_t>& words) noexcept;

using RtLocalShadowsUnpackTestSink = void (*)(void* gfx_ctx) noexcept;
void rt_local_shadows_set_unpack_test_sink(RtLocalShadowsUnpackTestSink sink) noexcept;

} // namespace host::app
