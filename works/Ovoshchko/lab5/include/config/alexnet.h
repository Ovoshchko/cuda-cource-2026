#pragma once

#include <array>
#include <cstddef>

namespace lab5 {

struct ConvSpec {
  int output_channels;
  int kernel_size;
  int padding;
  bool max_pool;
};

inline constexpr std::array<ConvSpec, 5> kConvSpecs{{
    {64, 3, 1, true},
    {192, 5, 2, true},
    {384, 3, 1, false},
    {256, 3, 1, false},
    {256, 3, 1, true},
}};

inline constexpr int kAutotuneRepeats = 5;
inline constexpr int kPoolSize = 2;
inline constexpr int kHidden1 = 512;
inline constexpr int kHidden2 = 256;
inline constexpr float kNormEpsilon = 1e-5f;
inline constexpr std::size_t kWorkspaceBytes = 32 * 1024 * 1024;

static_assert(kPoolSize > 0 && kHidden1 > 0 && kHidden2 > 0);

}  // namespace lab5
