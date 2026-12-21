#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace lab5 {

inline constexpr std::uint32_t default_seed_constant = 42;
inline constexpr float default_momentum_constant = 0.0f;
inline constexpr float default_weight_decay_constant = 0.0f;
inline constexpr std::size_t validation_divisor_constant = 10;
static_assert(validation_divisor_constant > 1);

enum class HostStaging { kPinned, kPageable };

struct TrainingOptions {
  std::size_t epochs = 10;
  std::size_t batch_size = 32;
  std::uint32_t seed = default_seed_constant;
  float learning_rate = 0.01f;
  float momentum = default_momentum_constant;
  float weight_decay = default_weight_decay_constant;
  std::optional<std::size_t> lr_drop_after;
  std::optional<float> lr_after_drop;
  std::optional<float> cosine_min_lr;
  std::optional<std::size_t> validation_count;
  bool augment = false;
  bool autotune = false;
  bool prefetch = false;
  bool gpu_preprocess = false;
  HostStaging staging = HostStaging::kPinned;

  float LearningRate(std::size_t epoch) const {
    if (cosine_min_lr && epochs > 1) {
      const double progress = static_cast<double>(epoch) / (epochs - 1);
      const double weight = 0.5 * (1.0 + std::cos(std::acos(-1.0) * progress));
      return *cosine_min_lr + (learning_rate - *cosine_min_lr) * weight;
    }
    return lr_drop_after && epoch >= *lr_drop_after
               ? lr_after_drop.value_or(learning_rate)
               : learning_rate;
  }
};

}  // namespace lab5
