#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "kernels.h"

namespace {

constexpr std::array kModeNames{
    std::pair{MatmulMode::kBased, std::string_view("naive")},
    std::pair{MatmulMode::kTiling, std::string_view("tiled")},
    std::pair{MatmulMode::kTilingPadded, std::string_view("tiled-padded")},
    std::pair{MatmulMode::kRegisterBased, std::string_view("register")},
    std::pair{MatmulMode::kTexture, std::string_view("texture")},
    std::pair{MatmulMode::kLibrary, std::string_view("cublas")},
};

template <MatmulMode Mode>
__global__ void MatmulKernel(const float *a, const float *b, float *c,
                             std::size_t m, std::size_t k, std::size_t n);

template <>
__global__ void MatmulKernel<MatmulMode::kBased>(const float *a, const float *b,
                                                 float *c, std::size_t m,
                                                 std::size_t k, std::size_t n) {
  const std::size_t first_row =
      static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  const std::size_t first_col =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t row_step = static_cast<std::size_t>(gridDim.y) * blockDim.y;
  const std::size_t col_step = static_cast<std::size_t>(gridDim.x) * blockDim.x;

  for (std::size_t row = first_row; row < m; row += row_step) {
    for (std::size_t col = first_col; col < n; col += col_step) {
      float sum = 0.0f;
      for (std::size_t i = 0; i < k; ++i) {
        sum += a[row * k + i] * b[i * n + col];
      }
      c[row * n + col] = sum;
    }
  }
}

template <unsigned int TileSize, bool Padded>
__global__ void MatmulTiledKernel(const float *a, const float *b, float *c,
                                  std::size_t m, std::size_t k, std::size_t n) {
  const std::size_t tile_size = TileSize == 0 ? blockDim.x : TileSize;
  const std::size_t stride = tile_size + Padded;

  extern __shared__ float shared[];

  float *tile_a = shared;
  float *tile_b = shared + tile_size * stride;

  const std::size_t tx = threadIdx.x;
  const std::size_t ty = threadIdx.y;

  const std::size_t row = blockIdx.y * tile_size + ty;
  const std::size_t col = blockIdx.x * tile_size + tx;

  const std::size_t local_idx = ty * stride + tx;

  const std::size_t tile_count = (k + tile_size - 1) / tile_size;

  float sum = 0.0f;

  for (std::size_t t = 0; t < tile_count; ++t) {
    const std::size_t a_col = t * tile_size + tx;
    const std::size_t b_row = t * tile_size + ty;

    tile_a[local_idx] = (row < m && a_col < k) ? a[row * k + a_col] : 0.0f;

    tile_b[tx * stride + ty] =
        (b_row < k && col < n) ? b[b_row * n + col] : 0.0f;

    __syncthreads();

    for (std::size_t i = 0; i < tile_size; ++i) {
      sum += tile_a[ty * stride + i] * tile_b[tx * stride + i];
    }

    __syncthreads();
  }

  if (row < m && col < n) {
    c[row * n + col] = sum;
  }
}

template <bool Padded>
void LaunchTiled(const float *a, const float *b, float *c,
                 const MatrixShape &shape, const LaunchConfig &config) {
  switch (config.block.x) {
    case 8:
      MatmulTiledKernel<8, Padded>
          <<<config.grid, config.block, config.shared_mem>>>(a, b, c, shape.m,
                                                             shape.k, shape.n);
      break;
    case 16:
      MatmulTiledKernel<16, Padded>
          <<<config.grid, config.block, config.shared_mem>>>(a, b, c, shape.m,
                                                             shape.k, shape.n);
      break;
    case 32:
      MatmulTiledKernel<32, Padded>
          <<<config.grid, config.block, config.shared_mem>>>(a, b, c, shape.m,
                                                             shape.k, shape.n);
      break;
    default:
      MatmulTiledKernel<0, Padded>
          <<<config.grid, config.block, config.shared_mem>>>(a, b, c, shape.m,
                                                             shape.k, shape.n);
      break;
  }
}

template <>
__global__ void MatmulKernel<MatmulMode::kRegisterBased>(
    const float *a, const float *b, float *c, std::size_t m, std::size_t k,
    std::size_t n) {
  const std::size_t row =
      (static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y) *
      kRegisterTileSide;

  const std::size_t col =
      (static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x) *
      kRegisterTileSide;

  if (row >= m || col >= n) {
    return;
  }

  float sums[kRegisterTileSide][kRegisterTileSide] = {};

  for (std::size_t i = 0; i < k; ++i) {
    float reg_a[kRegisterTileSide];
    float reg_b[kRegisterTileSide];

#pragma unroll
    for (std::size_t r = 0; r < kRegisterTileSide; ++r) {
      reg_a[r] = (row + r < m) ? a[(row + r) * k + i] : 0.0f;
    }

#pragma unroll
    for (std::size_t s = 0; s < kRegisterTileSide; ++s) {
      reg_b[s] = (col + s < n) ? b[i * n + col + s] : 0.0f;
    }

#pragma unroll
    for (std::size_t r = 0; r < kRegisterTileSide; ++r) {
#pragma unroll
      for (std::size_t s = 0; s < kRegisterTileSide; ++s) {
        sums[r][s] += reg_a[r] * reg_b[s];
      }
    }
  }

#pragma unroll
  for (std::size_t r = 0; r < kRegisterTileSide; ++r) {
#pragma unroll
    for (std::size_t s = 0; s < kRegisterTileSide; ++s) {
      if (row + r < m && col + s < n) {
        c[(row + r) * n + col + s] = sums[r][s];
      }
    }
  }
}

}  // namespace

MatmulMode ParseMatmulMode(std::string_view name) {
  for (const auto &[mode, label] : kModeNames) {
    if (name == label) {
      return mode;
    }
  }
  throw std::invalid_argument("Unknown multiplication mode: " +
                              std::string(name));
}

std::string_view MatmulModeName(MatmulMode mode) {
  for (const auto &[candidate, name] : kModeNames) {
    if (mode == candidate) {
      return name;
    }
  }
  throw std::invalid_argument("Unknown multiplication mode");
}

LaunchConfig MakeMatmulConfig(MatmulMode mode, const MatrixShape &shape,
                              unsigned int block_side,
                              const cudaDeviceProp &device) {
  if (shape.m == 0 || shape.n == 0 || block_side == 0 ||
      block_side > static_cast<unsigned int>(device.maxThreadsDim[0]) ||
      block_side > static_cast<unsigned int>(device.maxThreadsDim[1]) ||
      block_side >
          static_cast<unsigned int>(device.maxThreadsPerBlock) / block_side) {
    throw std::invalid_argument("Block dimensions exceed GPU limits");
  }

  const auto thread_tile =
      mode == MatmulMode::kRegisterBased ? kRegisterTileSide : 1u;
  const std::size_t block_tile =
      static_cast<std::size_t>(block_side) * thread_tile;
  const auto cols = 1 + (shape.n - 1) / block_tile;
  const auto rows = 1 + (shape.m - 1) / block_tile;
  const auto max_cols = static_cast<std::size_t>(device.maxGridSize[0]);
  const auto max_rows = static_cast<std::size_t>(device.maxGridSize[1]);
  const bool tiled =
      mode == MatmulMode::kTiling || mode == MatmulMode::kTilingPadded;
  const bool needs_full_grid = tiled || mode == MatmulMode::kRegisterBased;
  if (needs_full_grid && (cols > max_cols || rows > max_rows)) {
    throw std::runtime_error("Launch exceeds GPU grid limits");
  }
  const auto stride = block_side + (mode == MatmulMode::kTilingPadded);
  const std::size_t shared =
      tiled ? 2 * sizeof(float) * block_side * stride : 0;
  if (shared > device.sharedMemPerBlock) {
    throw std::runtime_error("Launch exceeds shared memory per block");
  }
  return {dim3(static_cast<unsigned int>(std::min(cols, max_cols)),
               static_cast<unsigned int>(std::min(rows, max_rows))),
          dim3(block_side, block_side), shared};
}

cudaError_t RunMatmul(MatmulMode mode, const float *a, const float *b, float *c,
                      const MatrixShape &shape, const LaunchConfig &config) {
  switch (mode) {
    case MatmulMode::kBased:
      MatmulKernel<MatmulMode::kBased>
          <<<config.grid, config.block, config.shared_mem>>>(a, b, c, shape.m,
                                                             shape.k, shape.n);
      break;
    case MatmulMode::kTiling:
      LaunchTiled<false>(a, b, c, shape, config);
      break;
    case MatmulMode::kTilingPadded:
      LaunchTiled<true>(a, b, c, shape, config);
      break;
    case MatmulMode::kRegisterBased:
      MatmulKernel<MatmulMode::kRegisterBased>
          <<<config.grid, config.block, config.shared_mem>>>(a, b, c, shape.m,
                                                             shape.k, shape.n);
      break;
    case MatmulMode::kTexture:
      return RunTexture(a, b, c, shape, config);
    case MatmulMode::kLibrary:
    default:
      return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

cublasStatus_t RunCublas(cublasHandle_t handle, const float *a, const float *b,
                         float *c, const MatrixShape &shape) {
  constexpr auto kMaxDimension =
      static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (shape.m > kMaxDimension || shape.k > kMaxDimension ||
      shape.n > kMaxDimension) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  const auto rows = static_cast<int>(shape.m);
  const auto inner = static_cast<int>(shape.k);
  const auto cols = static_cast<int>(shape.n);
  const float alpha = 1.0f;
  const float beta = 0.0f;

  return cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, cols, rows, inner,
                     &alpha, b, cols, a, inner, &beta, c, cols);
}
