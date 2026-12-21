// vkx-native: no built-in shader overrides. The shared tree compiled lifted title shaders in here; this build ships
// none, so every program goes through the translator. A local overlay can still be given at run time.

extern "C" const uint32_t g_dlss_rr_spatial_bypass_overrides_blob[];

struct DlssRrSpatialBypassOverridesData {
    uint64_t hash;
    std::string_view name;
    uint32_t spirv_word_offset;
    uint32_t spirv_word_count;
    uint32_t batched_word_offset;
    uint32_t batched_word_count;
    std::string_view description;
};

inline constexpr std::array<DlssRrSpatialBypassOverridesData, 0> kDlssRrSpatialBypassOverrides = {};
