#pragma once

#include <cstddef>

namespace lab5 {

inline constexpr unsigned int model_threads_constant = 256;
inline constexpr unsigned int softmax_threads_constant = 256;
inline constexpr unsigned int scan_threads_constant = 256;

static_assert(model_threads_constant > 0 && model_threads_constant <= 1024);
static_assert(softmax_threads_constant > 0 && softmax_threads_constant <= 1024);
static_assert(scan_threads_constant > 1 && scan_threads_constant <= 1024 &&
              (scan_threads_constant & (scan_threads_constant - 1)) == 0);

namespace layernorm {

inline constexpr std::size_t group_size_constant = 4;
inline constexpr unsigned int backward_threads_constant = 128;
inline constexpr unsigned int feature_tile_constant = 32;
inline constexpr unsigned int row_tile_constant = 4;
inline constexpr std::size_t max_parts_constant = 16;
inline constexpr std::size_t max_forward_blocks_constant = 65535;

constexpr int ForwardThreads(std::size_t features) {
  return features >= 2048 ? 512 : (features <= 128 ? 128 : 256);
}

static_assert(group_size_constant > 0 && max_forward_blocks_constant > 0);
static_assert(backward_threads_constant > 0 &&
              backward_threads_constant <= 1024 &&
              (backward_threads_constant & (backward_threads_constant - 1)) ==
                  0);
static_assert(feature_tile_constant > 0 && row_tile_constant > 0 &&
              feature_tile_constant * row_tile_constant <= 1024);
static_assert(max_parts_constant > 0 && max_parts_constant <= 65535);

}  // namespace layernorm

}  // namespace lab5
