#pragma once

#include "kernels.h"

class TextureInputs {
 public:
  TextureInputs() = default;
  ~TextureInputs();
  TextureInputs(const TextureInputs &) = delete;
  TextureInputs &operator=(const TextureInputs &) = delete;

  cudaError_t Initialize(const float *a, const float *b,
                         const MatrixShape &shape);

 private:
  friend cudaError_t RunTexture(const TextureInputs &inputs, float *c,
                                const LaunchConfig &config);

  cudaTextureObject_t tex_a_ = 0;
  cudaTextureObject_t tex_b_ = 0;
  MatrixShape shape_{};
};

cudaError_t RunTexture(const TextureInputs &inputs, float *c,
                       const LaunchConfig &config);
