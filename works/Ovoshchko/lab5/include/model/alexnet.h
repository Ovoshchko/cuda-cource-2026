#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "config/training.h"
#include "cuda_stream.h"

namespace lab5 {

struct ActivationSnapshot {
  std::string name;
  std::vector<std::size_t> shape;
  std::vector<float> values;
};

class AlexNet {
 public:
  explicit AlexNet(std::size_t max_batch_size,
                   std::uint32_t seed = default_seed_constant,
                   CudaStream stream = nullptr,
                   float momentum = default_momentum_constant,
                   float weight_decay = default_weight_decay_constant,
                   bool autotune = false);
  ~AlexNet();

  // The caller keeps the NCHW device input alive through Backward.
  // The model owns the device logits [batch_size, 100].
  const float *Forward(const float *images, std::size_t batch_size);
  void Backward(const float *logit_gradients);
  void Step(float learning_rate);

  std::vector<float> GetParameters() const;
  // SetParameters throws std::invalid_argument for a mismatched parameter
  // count.
  void SetParameters(const std::vector<float> &parameters);
  std::vector<float> GetGradients() const;
  // Test hook: return selected intermediate outputs from the last Forward.
  std::vector<ActivationSnapshot> GetActivations() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace lab5
