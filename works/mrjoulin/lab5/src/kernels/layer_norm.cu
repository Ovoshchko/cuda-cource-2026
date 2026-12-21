/**
 * @file layer_norm.cu
 * @brief LayerNorm kernels: one warp per row for the forward pass and for dx,
 * one thread per feature for dgamma and dbeta.
 */

#include "kernels/layer_norm.h"

// Standard library and project headers.
#include <cstddef>

#include "kernels/warp.h"
#include "utils/cuda_utils.h"

namespace lab5 {
namespace {

constexpr int norm_block = 256;
constexpr int rows_per_block = norm_block / warp_size;
constexpr int param_block = 128;

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

// Warp w of the block handles row blockIdx.x * rows_per_block + w. The row is
// read twice (mean, then variance around it) and a third time for y; it stays
// in L1, and the two-pass variance avoids cancellation in E[x^2] - mu^2.
__global__ void __launch_bounds__(norm_block)
    LayerNormForwardKernel(const float* __restrict__ x,
                           const float* __restrict__ gamma,
                           const float* __restrict__ beta, int n, int features,
                           float* __restrict__ y, float* __restrict__ mean,
                           float* __restrict__ rstd) {
  const int row = blockIdx.x * rows_per_block + threadIdx.x / warp_size;
  const int lane = threadIdx.x % warp_size;
  if (row >= n) {
    return;
  }
  const float* in = x + static_cast<std::size_t>(row) * features;
  float* out = y + static_cast<std::size_t>(row) * features;
  const float inv_f = 1.0f / static_cast<float>(features);

  float sum = 0.0f;
  for (int j = lane; j < features; j += warp_size) {
    sum += in[j];
  }
  const float mu = WarpSum(sum) * inv_f;
  float sq = 0.0f;
  for (int j = lane; j < features; j += warp_size) {
    const float d = in[j] - mu;
    sq += d * d;
  }
  const float r = rsqrtf(WarpSum(sq) * inv_f + layer_norm_eps);
  for (int j = lane; j < features; j += warp_size) {
    out[j] = gamma[j] * ((in[j] - mu) * r) + beta[j];
  }
  if (lane == 0) {
    mean[row] = mu;
    rstd[row] = r;
  }
}

// dx for one row per warp: two sums over the row, then the elementwise
// formula.
__global__ void __launch_bounds__(norm_block) LayerNormDxKernel(
    const float* __restrict__ x, const float* __restrict__ gamma,
    const float* __restrict__ mean, const float* __restrict__ rstd,
    const float* __restrict__ dy, int n, int features, float* __restrict__ dx) {
  const int row = blockIdx.x * rows_per_block + threadIdx.x / warp_size;
  const int lane = threadIdx.x % warp_size;
  if (row >= n) {
    return;
  }
  const std::size_t base = static_cast<std::size_t>(row) * features;
  const float mu = mean[row];
  const float r = rstd[row];
  float sum_g = 0.0f;
  float sum_gx = 0.0f;
  for (int j = lane; j < features; j += warp_size) {
    const float g = gamma[j] * dy[base + j];
    sum_g += g;
    sum_gx += g * (x[base + j] - mu) * r;
  }
  const float inv_f = 1.0f / static_cast<float>(features);
  const float mean_g = WarpSum(sum_g) * inv_f;
  const float mean_gx = WarpSum(sum_gx) * inv_f;
  for (int j = lane; j < features; j += warp_size) {
    const float xhat = (x[base + j] - mu) * r;
    dx[base + j] = r * (gamma[j] * dy[base + j] - mean_g - xhat * mean_gx);
  }
}

// Thread j sums column j over the rows; neighbouring threads read
// neighbouring floats of a row. A fixed summation order keeps it
// deterministic.
__global__ void LayerNormParamKernel(const float* __restrict__ x,
                                     const float* __restrict__ mean,
                                     const float* __restrict__ rstd,
                                     const float* __restrict__ dy, int n,
                                     int features, float* __restrict__ dgamma,
                                     float* __restrict__ dbeta) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= features) {
    return;
  }
  float sum_gamma = 0.0f;
  float sum_beta = 0.0f;
  for (int row = 0; row < n; ++row) {
    const std::size_t i = static_cast<std::size_t>(row) * features + j;
    sum_gamma += dy[i] * (x[i] - mean[row]) * rstd[row];
    sum_beta += dy[i];
  }
  dgamma[j] = sum_gamma;
  dbeta[j] = sum_beta;
}

int RowGrid(int n) { return (n + rows_per_block - 1) / rows_per_block; }

}  // namespace

// ---------------------------------------------------------------------------
// Host launchers
// ---------------------------------------------------------------------------

void LayerNormForward(const float* d_x, const float* d_gamma,
                      const float* d_beta, int n, int features, float* d_y,
                      float* d_mean, float* d_rstd, cudaStream_t stream) {
  LayerNormForwardKernel<<<RowGrid(n), norm_block, 0, stream>>>(
      d_x, d_gamma, d_beta, n, features, d_y, d_mean, d_rstd);
  CUDA_CHECK(cudaGetLastError());
}

void LayerNormBackward(const float* d_x, const float* d_gamma,
                       const float* d_mean, const float* d_rstd,
                       const float* d_dy, int n, int features, float* d_dx,
                       float* d_dgamma, float* d_dbeta, cudaStream_t stream) {
  LayerNormDxKernel<<<RowGrid(n), norm_block, 0, stream>>>(
      d_x, d_gamma, d_mean, d_rstd, d_dy, n, features, d_dx);
  CUDA_CHECK(cudaGetLastError());
  const int grid = (features + param_block - 1) / param_block;
  LayerNormParamKernel<<<grid, param_block, 0, stream>>>(
      d_x, d_mean, d_rstd, d_dy, n, features, d_dgamma, d_dbeta);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace lab5
