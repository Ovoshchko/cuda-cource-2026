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

inline constexpr std::array<ConvSpec, 5> conv_specs_constant{{
    {64, 3, 1, true},
    {192, 5, 2, true},
    {384, 3, 1, false},
    {256, 3, 1, false},
    {256, 3, 1, true},
}};

inline constexpr int autotune_repeats_constant = 5;
inline constexpr int pool_size_constant = 2;
inline constexpr int hidden1_constant = 512;
inline constexpr int hidden2_constant = 256;
inline constexpr float norm_epsilon_constant = 1e-5f;
inline constexpr std::size_t workspace_bytes_constant = 32 * 1024 * 1024;

static_assert(pool_size_constant > 0 && hidden1_constant > 0 &&
              hidden2_constant > 0);

}  // namespace lab5
