#pragma once

#include <cstddef>

namespace lab5 {

inline constexpr unsigned int kModelThreads = 256;
inline constexpr unsigned int kSoftmaxThreads = 256;
inline constexpr unsigned int kScanThreads = 256;

static_assert(kModelThreads > 0 && kModelThreads <= 1024);
static_assert(kSoftmaxThreads > 0 && kSoftmaxThreads <= 1024);
static_assert(kScanThreads > 1 && kScanThreads <= 1024 &&
              (kScanThreads & (kScanThreads - 1)) == 0);

namespace layernorm {

inline constexpr std::size_t kGroupSize = 4;
inline constexpr unsigned int kBackwardThreads = 128;
inline constexpr unsigned int kFeatureTile = 32;
inline constexpr unsigned int kRowTile = 4;
inline constexpr std::size_t kMaxParts = 16;
inline constexpr std::size_t kMaxForwardBlocks = 65535;

constexpr int ForwardThreads(std::size_t features) {
  return features >= 2048 ? 512 : (features <= 128 ? 128 : 256);
}

static_assert(kGroupSize > 0 && kMaxForwardBlocks > 0);
static_assert(kBackwardThreads > 0 && kBackwardThreads <= 1024 &&
              (kBackwardThreads & (kBackwardThreads - 1)) == 0);
static_assert(kFeatureTile > 0 && kRowTile > 0 &&
              kFeatureTile * kRowTile <= 1024);
static_assert(kMaxParts > 0 && kMaxParts <= 65535);

}  // namespace layernorm

}  // namespace lab5
