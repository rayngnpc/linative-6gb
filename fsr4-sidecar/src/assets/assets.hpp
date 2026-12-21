// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 fsr4-vk contributors.
// See LICENSE in the project root.

#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace fsr4assets {
struct Scope { explicit Scope(const std::filesystem::path&); ~Scope(); const std::filesystem::path* previous; };
bool exists(const std::filesystem::path&);
inline bool isEmbedded(const std::filesystem::path&) { return false; }
std::vector<uint8_t> read(const std::filesystem::path&);
}

namespace fsr4assets {
std::vector<std::uint8_t> applyDelta(std::span<const std::uint8_t> base,
                                     std::span<const std::uint8_t> delta);
}

namespace fsr4assets {
std::string sha256(std::span<const std::uint8_t> bytes);
void verifySha256(std::span<const std::uint8_t> bytes, const char* expected);
} // namespace fsr4assets
