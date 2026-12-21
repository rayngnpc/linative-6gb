#pragma once
// vkx: the one part of the shared port's host_config.h the translation provider (host/app/translation.cpp) reads.
#include <cstdint>
#include <string>

namespace host::app {

struct TranslatorConfig {
    bool loop_guard = false;         // Input::loop_guard_faults (--loop-guard)
    bool sampler_faults = false;     // Input::unwritten_sampler_faults (--sampler-faults)
    bool aligned_wide_loads = false; // Input::aligned_wide_loads (opt-in)
    uint8_t xlat_fast_math = 0;      // PerfConfig::xlat_fast_math (folded into effective_translator_version)
    std::string shader_override_dir; // <16-hex>.spv replacements; empty: none
    bool custom_compute_only = false;
    bool operator==(const TranslatorConfig&) const = default;
};

} // namespace host::app
