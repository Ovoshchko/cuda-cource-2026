#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <string_view>

#include "matrix_shape.h"

enum class MatmulMode {
  kBased,
  kTiling,
  kTilingPadded,
  kLibrary,
  kRegisterBased,
  kTexture
};

struct LaunchConfig {
  dim3 grid;
  dim3 block;
  std::size_t shared_mem = 0;
};

inline constexpr unsigned int kDefaultBlockSide = 16;
inline constexpr unsigned int kRegisterTileSide = 2;

MatmulMode ParseMatmulMode(std::string_view name);
std::string_view MatmulModeName(MatmulMode mode);
LaunchConfig MakeMatmulConfig(MatmulMode mode, const MatrixShape &shape,
                              unsigned int block_side,
                              const cudaDeviceProp &device);

cudaError_t RunMatmul(MatmulMode mode, const float *a, const float *b, float *c,
                      const MatrixShape &shape, const LaunchConfig &config);
cudaError_t RunTexture(const float *a, const float *b, float *c,
                       const MatrixShape &shape, const LaunchConfig &config);
cublasStatus_t RunCublas(cublasHandle_t handle, const float *a, const float *b,
                         float *c, const MatrixShape &shape);
