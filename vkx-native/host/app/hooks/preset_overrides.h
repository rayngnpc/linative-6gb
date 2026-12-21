#pragma once
// Runtime CSystemSettings_ApplyNamedPreset overrides (0x141d706aa):
// Unifies native display resolution (resolutionFullscreen + uiOverlay), --fps-limit (frameRateLimit),
// and --graphics-preset (ps5_pro, ps5_pro_recording, recording_max, series_s, safe_mode) in memory
// right after parManager_DeserializeNode populates rage__fwSettings — zero presets.zmt file patching.

#include "patch_site.h"

#include <cstdint>
#include <string>
#include <string_view>

namespace host::app {

// Exact verified byte offsets inside rage__fwSettings (from local/native/structures/structures.json +
// title.exe 0x141d704f0):
//   CSystemSettings (0xbbade83d) starts at +0x450:
//     graphics         (rage__fwGraphicsSettings, 0x299f3ebe) at +0x460
//     advancedGraphics (0x66dc3753)                           at +0x4e0
//     video            (0xb8861789)                           at +0x628
namespace fw_settings_offset {
inline constexpr size_t kSystemSettings = 0x450;
inline constexpr size_t kGraphics = kSystemSettings + 0x010;         // 0x460
inline constexpr size_t kAdvancedGraphics = kSystemSettings + 0x090; // 0x4e0
inline constexpr size_t kVideo = kSystemSettings + 0x1d8;            // 0x628
inline constexpr size_t kAi = kSystemSettings + 0x228;               // 0x678
inline constexpr size_t kPopulation = kSystemSettings + 0x270;       // 0x6c0
inline constexpr size_t kPhysics = kSystemSettings + 0x288;          // 0x6d8

// rage__fwGraphicsSettings (enum 0xaae5818c: Low=0, Medium=1, High=2, Ultra=3)
inline constexpr size_t kAmbientLightingQuality = kGraphics + 0x34;    // 0x494 (int32)
inline constexpr size_t kDirectionalShadowQuality = kGraphics + 0x40;  // 0x4a0 (int32)
inline constexpr size_t kGlobalIlluminationQuality = kGraphics + 0x48; // 0x4a8 (int32)
inline constexpr size_t kHairQuality = kGraphics + 0x50;               // 0x4b0 (int32)
inline constexpr size_t kLocalShadowQuality = kGraphics + 0x58;        // 0x4b8 (int32)
inline constexpr size_t kParticleQuality = kGraphics + 0x60;           // 0x4c0 (int32)
inline constexpr size_t kReflectionQuality = kGraphics + 0x64;         // 0x4c4 (int32)
inline constexpr size_t kSubsurfaceScatterQuality = kGraphics + 0x68;  // 0x4c8 (int32)
inline constexpr size_t kTessellation = kGraphics + 0x70;              // 0x4d0 (int32)
inline constexpr size_t kTextureQuality = kGraphics + 0x74;            // 0x4d4 (int32)
inline constexpr size_t kVolumetricsQuality = kGraphics + 0x78;        // 0x4d8 (int32)
inline constexpr size_t kWaterQuality = kGraphics + 0x7c;              // 0x4dc (int32)

// advancedGraphics (0x66dc3753)
inline constexpr size_t kAlphaTransmission = kAdvancedGraphics + 0x14;                   // 0x4f4 (int32)
inline constexpr size_t kBvhQuality = kAdvancedGraphics + 0x18;                          // 0x4f8 (int32)
inline constexpr size_t kDecalQuality = kAdvancedGraphics + 0x20;                        // 0x500 (int32)
inline constexpr size_t kDeepSurfaceQuality = kAdvancedGraphics + 0x28;                  // 0x508 (int32)
inline constexpr size_t kDirectionalScreenSpaceShadowQuality = kAdvancedGraphics + 0x2c; // 0x50c (float)
inline constexpr size_t kFurDisplayQuality = kAdvancedGraphics + 0x34;                   // 0x514 (int32)
inline constexpr size_t kGrassLod = kAdvancedGraphics + 0x38;                            // 0x518 (float)
inline constexpr size_t kHairGpuMemoryBudget = kAdvancedGraphics + 0x3c;                 // 0x51c (int32)
inline constexpr size_t kHairSimulationQuality = kAdvancedGraphics + 0x40;               // 0x520 (int32)
inline constexpr size_t kLodScale = kAdvancedGraphics + 0x44;                            // 0x524 (float)
inline constexpr size_t kMaxTexUpgradesPerFrame = kAdvancedGraphics + 0x80;              // 0x560 (int32)
inline constexpr size_t kTextureStreamingQuality = kAdvancedGraphics + 0x84;             // 0x564 (int32)
inline constexpr size_t kMotionBlur = kAdvancedGraphics + 0x8c;                          // 0x56c (uint8)
inline constexpr size_t kMotionBlurScale = kAdvancedGraphics + 0x94;                     // 0x574 (float)
inline constexpr size_t kParticleLightingQuality = kAdvancedGraphics + 0x98;             // 0x578 (int32)
inline constexpr size_t kPedMaxTextureQuality = kAdvancedGraphics + 0x9c;                // 0x57c (int32)
inline constexpr size_t kRtDirectionalShadows = kAdvancedGraphics + 0xa8;                // 0x588 (int32)
inline constexpr size_t kRtLocalShadows = kAdvancedGraphics + 0xac;                      // 0x58c (int32)
inline constexpr size_t kRtLodLightShadows = kAdvancedGraphics + 0xb0;                   // 0x590 (uint8)
inline constexpr size_t kRtDynamicShadows = kAdvancedGraphics + 0xb1;                    // 0x591 (uint8)
inline constexpr size_t kShadowAlphaQuality = kAdvancedGraphics + 0xbc;                  // 0x59c (int32)
inline constexpr size_t kShadowAlphaTinted = kAdvancedGraphics + 0xc0;                   // 0x5a0 (uint8)
inline constexpr size_t kShadowGrassShadows = kAdvancedGraphics + 0xc4;                  // 0x5a4 (int32)
inline constexpr size_t kShadowLongShadows = kAdvancedGraphics + 0xc8;                   // 0x5a8 (uint8)
inline constexpr size_t kShadowParticleShadows = kAdvancedGraphics + 0xc9;               // 0x5a9 (uint8)
inline constexpr size_t kShadowSoftShadows = kAdvancedGraphics + 0xcc;                   // 0x5ac (int32)
inline constexpr size_t kSharpenEnabled = kAdvancedGraphics + 0xd0;                      // 0x5b0 (uint8)
inline constexpr size_t kTerrainQuality = kAdvancedGraphics + 0xdc;                      // 0x5bc (int32)
inline constexpr size_t kTerrainShadowQuality = kAdvancedGraphics + 0xe0;                // 0x5c0 (int32)
inline constexpr size_t kTreeQuality = kAdvancedGraphics + 0xe8;                         // 0x5c8 (int32)
inline constexpr size_t kTreeTessellationEnabled = kAdvancedGraphics + 0xec;             // 0x5cc (uint8)
inline constexpr size_t kImposterQuality = kAdvancedGraphics + 0xf0;                     // 0x5d0 (int32)
inline constexpr size_t kVehicleMaxTextureQuality = kAdvancedGraphics + 0xf8;            // 0x5d8 (int32)
inline constexpr size_t kVehicleHDCount = kAdvancedGraphics + 0xfc;                      // 0x5dc (int32)
inline constexpr size_t kVolumetricsLightingQuality = kAdvancedGraphics + 0x100;         // 0x5e0 (int32)
inline constexpr size_t kVolumetricsRaymarchQuality = kAdvancedGraphics + 0x104;         // 0x5e4 (int32)
inline constexpr size_t kVolumetricsRaymarchResUnclamped = kAdvancedGraphics + 0x108;    // 0x5e8 (uint8)
inline constexpr size_t kWaterSimulationQuality = kAdvancedGraphics + 0x124;             // 0x604 (int32)
inline constexpr size_t kWaterSurfaceWaveSimQuality = kAdvancedGraphics + 0x128;         // 0x608 (int32)
inline constexpr size_t kWaterTessellationQuality = kAdvancedGraphics + 0x12c;           // 0x60c (int32)
inline constexpr size_t kWeaponMaxTextureQuality = kAdvancedGraphics + 0x130;            // 0x610 (int32)
inline constexpr size_t kWorldHeightShadowQuality = kAdvancedGraphics + 0x134;           // 0x614 (float)
inline constexpr size_t kTimecycleQuality = kAdvancedGraphics + 0x13c;                   // 0x61c (int32)

// video (0xb8861789)
inline constexpr size_t kUiOverlay = kVideo + 0x10;        // 0x638 (uint8)
inline constexpr size_t kUiOverlayWidth = kVideo + 0x14;   // 0x63c (uint32)
inline constexpr size_t kUiOverlayHeight = kVideo + 0x18;  // 0x640 (uint32)
inline constexpr size_t kResolutionWidth = kVideo + 0x2c;  // 0x654 (uint32)
inline constexpr size_t kResolutionHeight = kVideo + 0x30; // 0x658 (uint32)
inline constexpr size_t kFrameRateLimit = kVideo + 0x38;   // 0x660 (uint32)

// ai (rage__fwAiSettings, 0x45fe06e3)
inline constexpr size_t kAiBehavior = kAi + 0x10;    // 0x688 (int32)
inline constexpr size_t kAiComponents = kAi + 0x14;  // 0x68c (int32)
inline constexpr size_t kAiMotion = kAi + 0x18;      // 0x690 (int32)
inline constexpr size_t kAiTimeslicing = kAi + 0x1c; // 0x694 (int32)

// population (rage__fwPopulationSettings, 0x43f0fd02)
inline constexpr size_t kPedDensity = kPopulation + 0x10;     // 0x6d0 (int32)
inline constexpr size_t kVehicleDensity = kPopulation + 0x14; // 0x6d4 (int32)

// physics (rage__fwPhysicsSettings, 0xd85bc3ee)
inline constexpr size_t kPhysicsQuality = kPhysics + 0x10;    // 0x6e8 (int32)
inline constexpr size_t kMinStructSize = kPhysicsQuality + 4; // 0x6ec
} // namespace fw_settings_offset

// Enum 0xaae5818c (local/native/structures/enums.json).
enum class QualityLevel : int32_t {
    Low = 0,
    Medium = 1,
    High = 2,
    Ultra = 3,
};

struct PresetOverrideConfig {
    std::string preset = "medium"; // low|medium|high|very_high|ultra|safe_mode (console aliases accepted)
    uint32_t fps_limit = 0;        // 0 = leave preset's frameRateLimit untouched
    uint32_t display_width = 0;    // non-zero: override resolutionFullscreen & set uiOverlay (interface_plane_wanted)
    uint32_t display_height = 0;
    bool interface_plane = false;  // set at hooks_finish only after both UI pool sizes were written
    uint32_t plane_width = 3840u;  // the interface plane's size (interface_plane_size): 3840x2160, or the canvas for
    uint32_t plane_height = 2160u; // the HUD at the screen edges

    // Individual PC graphics overrides applied on top of `preset` ("preset" / 0 = leave base preset untouched).
    std::string gi_quality = "preset";          // preset|low|medium|high|ultra
    std::string shadow_quality = "preset";      // preset|low|medium|high|ultra (directional + local + soft shadows)
    std::string rt_shadows = "preset";          // preset|off|medium|high|ultra (RT directional/local/LOD/dynamic)
    std::string reflection_quality = "preset";  // preset|low|medium|high|ultra
    std::string hair_quality = "preset";        // preset|low|medium|high|ultra
    std::string tessellation = "preset";        // preset|low|medium|high|ultra
    std::string volumetrics_quality = "preset"; // preset|low|medium|high|ultra (lighting + raymarch)
    std::string bvh_quality = "preset";         // preset|low|medium|high|ultra
    std::string texture_quality = "preset";     // preset|low|medium|high|ultra
    std::string terrain_quality = "preset";     // preset|low|medium|high|ultra
    std::string tree_quality = "preset";        // preset|low|medium|high|ultra
    std::string grass_quality = "preset";       // preset|low|medium|high|ultra (grass shadows + LOD)
    std::string water_quality = "preset";       // preset|low|medium|high|ultra (sim + surface waves + tessellation)
    std::string particle_quality = "preset";    // preset|low|medium|high|ultra (particles + lighting)
    std::string population_density = "preset";  // preset|low|medium|high|ultra (ped + vehicle density)
    std::string ped_density = "preset";         // preset|low|medium|high|ultra (pedestrians only; after population)
    std::string vehicle_density = "preset";     // preset|low|medium|high|ultra (vehicles only; after population)
    std::string ai_quality = "preset";          // preset|low|medium|high|ultra (behavior/components/motion/timeslicing)
    std::string physics_quality = "preset";     // preset|low|medium|high|ultra
    std::string motion_blur = "preset";         // preset|off|on
    std::string sharpen = "preset";             // preset|off|on
    uint32_t lod_scale = 0;                     // 0 = preset; 25..300 (%) -> float(lod_scale) / 100.0f
};

// Base preset hash key in presets.zmt for CSystemSettings_SelectConsolePreset (0x145b56bd5).
uint32_t preset_overrides_base_key(std::string_view preset) noexcept;

// The title's interface plane (video.uiOverlay with its size, as its Series S preset has it): the start screen,
// menus, map and HUD are drawn into a 3840x2160 buffer of their own, presented as PresentX's second plane and laid over
// the picture by vkx (gfx/interface_plane_draw.h). Its layout and Scaleform movies are made for 3840x2160 and drawn at
// their pixel sizes, so drawn into a smaller display buffer they come out too large (1.5x at 1440 lines). Wanted at
// smaller or wider display sizes when selected. At 4K separate the interface only for frame generation.
inline constexpr uint32_t kInterfacePlaneWidth = 3840u;
inline constexpr uint32_t kInterfacePlaneHeight = 2160u;
bool interface_plane_wanted(uint32_t display_width, uint32_t display_height, bool generating = false) noexcept;

// The HUD at the screen edges: the interface plane takes the display's shape at 4K height (3440x1440: 5160x2160,
// 2560x1080: 5120x2160, 5120x1440: 7680x2160), so the title's own layout anchors the HUD to the canvas's edges and
// the compositor's aspect fit fills the picture. The canvas is k times the display,
// k = max(2160/h, 3840/w, 1) / hud scale (80..150 %, 0: 100), longest side at most 16384, at most 6450x2700 pixels
// (the size up to which the render target heap needs no growth), both sides even; a smaller canvas draws the HUD
// larger. Without edges, or on a display that is not wider than 16:9, it is 3840x2160.
struct InterfacePlaneSize {
    uint32_t width = kInterfacePlaneWidth;
    uint32_t height = kInterfacePlaneHeight;
};
InterfacePlaneSize interface_plane_size(uint32_t display_width, uint32_t display_height, bool edges,
                                        uint32_t hud_scale_pct = 100) noexcept;

// The title's UI memory pool (0x14247ad45: 82 MiB with a Series S, 0x14247ad4a: 64 MiB otherwise) holds two interface
// targets at the display size, and with the interface plane its two 3840x2160 buffers as well: RGBA8 in 64 KiB tiles
// of 128x128 pixels, the whole rounded up to 2 MiB (the stock sizes are exactly that: two 4K targets in 64 MiB, two 4K
// buffers and two 1920x1080 targets in 82 MiB). The size the pool takes with the interface plane at this display size.
uint32_t interface_plane_ui_pool_bytes(uint32_t display_width, uint32_t display_height, bool plane = true) noexcept;
// The same with a plane of this size (0x0: no plane).
uint32_t interface_plane_ui_pool_bytes(uint32_t display_width, uint32_t display_height, uint32_t plane_width,
                                       uint32_t plane_height) noexcept;

// True if any field override needs to run after CSystemSettings_ApplyNamedPreset deserializes.
bool preset_overrides_needed(const PresetOverrideConfig& cfg) noexcept;
// One line with the preset's own values of the fields the overrides touch, before they are applied (base key, LOD
// scale, densities, quality levels), so a family can be set to another preset's value.
std::string preset_values_line(const uint8_t* fw_settings);

// Configures the active runtime override config (call before guest code runs).
void preset_overrides_configure(const PresetOverrideConfig& cfg);

// Pure C++ field override logic applied to `rage__fwSettings*` (directly unit-testable).
void preset_overrides_apply_to_struct(uint8_t* fw_settings, const PresetOverrideConfig& cfg) noexcept;

// CodePatchFunction entry & callback for `graphics.native-display-resolution`.
void* preset_overrides_stub_address() noexcept;
bool preset_overrides_on_applied(const PatchSite& site, std::string& err);

} // namespace host::app
