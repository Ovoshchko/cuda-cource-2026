#pragma once

#include <stdexcept>
#include <string>
#include <string_view>

enum class SobelMode { kGlobal, kShared, kPackedShuffle };

struct SobelVariant {
  SobelMode mode;
  std::string_view name;
};

inline constexpr SobelVariant sobel_variants[] = {
    {SobelMode::kGlobal, "global"},
    {SobelMode::kShared, "shared"},
    {SobelMode::kPackedShuffle, "packed-shuffle"},
};

inline SobelMode ParseSobelMode(std::string_view name) {
  for (const auto &variant : sobel_variants) {
    if (name == variant.name) {
      return variant.mode;
    }
  }
  throw std::invalid_argument("Unknown mode: " + std::string(name));
}
