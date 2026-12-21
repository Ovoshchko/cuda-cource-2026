#include <cuda_runtime.h>

#include <cstdint>

#include "config/kernels.h"
#include "cuda_utils.h"
#include "kernels/kernels.h"

namespace lab5 {
using namespace layernorm;

namespace {

struct WelfordState {
  float mu;
  float sigma2;
  float count;
};

__device__ __forceinline__ void WelfordUpdate(WelfordState &state, float val) {
  state.count += 1.0f;
  float delta = val - state.mu;
  state.mu += delta / state.count;
  float delta2 = val - state.mu;
  state.sigma2 += delta * delta2;
}

__device__ __forceinline__ WelfordState WelfordMerge(WelfordState state_a,
                                                     WelfordState state_b) {
  float total = state_a.count + state_b.count;
  if (total == 0.0f) {
    return {0.0f, 0.0f, 0.0f};
  }
  float delta = state_b.mu - state_a.mu;
  float ratio = state_b.count / total;
  state_a.mu += delta * ratio;
  state_a.sigma2 += state_b.sigma2 + delta * delta * state_a.count * ratio;
  state_a.count = total;
  return state_a;
}

__device__ __forceinline__ WelfordState WarpReduceWelford(WelfordState val) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    WelfordState other;
    other.mu = __shfl_xor_sync(0xffffffff, val.mu, mask);
    other.sigma2 = __shfl_xor_sync(0xffffffff, val.sigma2, mask);
    other.count = __shfl_xor_sync(0xffffffff, val.count, mask);
    val = WelfordMerge(val, other);
  }
  return val;
}

__device__ __forceinline__ WelfordState BlockReduceWelford(WelfordState val) {
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  int num_warps = blockDim.x >> 5;

  __shared__ float s_mu[32];
  __shared__ float s_sigma2[32];
  __shared__ float s_count[32];

  val = WarpReduceWelford(val);
  if (lane == 0) {
    s_mu[wid] = val.mu;
    s_sigma2[wid] = val.sigma2;
    s_count[wid] = val.count;
  }
  __syncthreads();

  if (wid == 0) {
    val.mu = (lane < num_warps) ? s_mu[lane] : 0.0f;
    val.sigma2 = (lane < num_warps) ? s_sigma2[lane] : 0.0f;
    val.count = (lane < num_warps) ? s_count[lane] : 0.0f;
    val = WarpReduceWelford(val);
    if (lane == 0) {
      s_mu[0] = val.mu;
      s_sigma2[0] = val.sigma2;
      s_count[0] = val.count;
    }
  }
  __syncthreads();

  return {s_mu[0], s_sigma2[0], s_count[0]};
}

__global__ void LayerNormForwardKernel(
    const float *__restrict__ input, const float *__restrict__ gamma,
    const float *__restrict__ beta, std::size_t rows, std::size_t features,
    float epsilon, float *__restrict__ output, float *__restrict__ mean,
    float *__restrict__ inverse_stddev) {
  const std::size_t first_col = group_size_constant * threadIdx.x;
  const std::size_t group_stride = group_size_constant * blockDim.x;

  for (std::size_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const float *row_input = input + row * features;
    float *row_output = output + row * features;
    WelfordState local{};

    std::size_t col = first_col;
    for (; col + group_size_constant <= features; col += group_stride) {
#pragma unroll
      for (std::size_t k = 0; k < group_size_constant; ++k) {
        WelfordUpdate(local, row_input[col + k]);
      }
    }
    for (; col < features; ++col) {
      WelfordUpdate(local, row_input[col]);
    }

    const WelfordState stats = BlockReduceWelford(local);
    const float variance = stats.sigma2 / static_cast<float>(features);
    const float inv_std = rsqrtf(variance + epsilon);
    if (threadIdx.x == 0) {
      mean[row] = stats.mu;
      inverse_stddev[row] = inv_std;
    }
    for (std::size_t col = threadIdx.x; col < features; col += blockDim.x) {
      const float normalized = (row_input[col] - stats.mu) * inv_std;
      row_output[col] = gamma[col] * normalized + beta[col];
    }

    if (row + gridDim.x < rows) {
      __syncthreads();
    }
  }
}

__global__ void LayerNormPartialParameterGradientsKernel(
    const float *input, const float *output_gradients, const float *mean,
    const float *inverse_stddev, std::size_t rows, std::size_t features,
    float *partial_gamma_gradients, float *partial_beta_gradients) {
  __shared__ float gamma_sums[row_tile_constant][feature_tile_constant];
  __shared__ float beta_sums[row_tile_constant][feature_tile_constant];
  const unsigned int x = threadIdx.x;
  const unsigned int y = threadIdx.y;
  const std::size_t col = std::size_t{blockIdx.x} * feature_tile_constant + x;

  float gamma_sum = 0.0f;
  float beta_sum = 0.0f;
  if (col < features) {
    for (std::size_t row = std::size_t{blockIdx.y} * row_tile_constant + y;
         row < rows; row += std::size_t{gridDim.y} * row_tile_constant) {
      const auto i = row * features + col;
      const float dy = output_gradients[i];
      gamma_sum += dy * ((input[i] - mean[row]) * inverse_stddev[row]);
      beta_sum += dy;
    }
  }
  gamma_sums[y][x] = gamma_sum;
  beta_sums[y][x] = beta_sum;
  __syncthreads();

  if (y == 0 && col < features) {
    for (unsigned int part = 1; part < row_tile_constant; ++part) {
      gamma_sum += gamma_sums[part][x];
      beta_sum += beta_sums[part][x];
    }
    const auto i = blockIdx.y * features + col;
    partial_gamma_gradients[i] = gamma_sum;
    partial_beta_gradients[i] = beta_sum;
  }
}

__global__ void LayerNormParameterGradientsKernel(
    const float *partial_gamma_gradients, const float *partial_beta_gradients,
    std::size_t num_parts, std::size_t features, float *gamma_gradients,
    float *beta_gradients) {
  const std::size_t col = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (col >= features) {
    return;
  }

  float gamma_sum = 0.0f;
  float beta_sum = 0.0f;
  for (std::size_t part = 0; part < num_parts; ++part) {
    const auto i = part * features + col;
    gamma_sum += partial_gamma_gradients[i];
    beta_sum += partial_beta_gradients[i];
  }
  gamma_gradients[col] = gamma_sum;
  beta_gradients[col] = beta_sum;
}

__device__ void ReduceGradientMeans(float sum_g, float sum_g_xhat,
                                    std::size_t features, float &mean_g,
                                    float &mean_g_xhat) {
  const unsigned int t = threadIdx.x;
  __shared__ float block_g[backward_threads_constant];
  __shared__ float block_g_xhat[backward_threads_constant];
  block_g[t] = sum_g;
  block_g_xhat[t] = sum_g_xhat;
  __syncthreads();
  for (unsigned int stride = backward_threads_constant / 2; stride > 0;
       stride /= 2) {
    if (t < stride) {
      block_g[t] += block_g[t + stride];
      block_g_xhat[t] += block_g_xhat[t + stride];
    }
    __syncthreads();
  }

  mean_g = block_g[0] / static_cast<float>(features);
  mean_g_xhat = block_g_xhat[0] / static_cast<float>(features);
}

__device__ __forceinline__ void ComputeGradientMeans(
    const float *x, const float *dy, const float *gamma, std::size_t features,
    std::size_t groups, float mu, float inv_std, float &mean_g,
    float &mean_g_xhat) {
  const unsigned int t = threadIdx.x;
  float sum_g = 0.0f;
  float sum_g_xhat = 0.0f;
  for (std::size_t group = t; group < groups; group += blockDim.x) {
    const float4 values = reinterpret_cast<const float4 *>(x)[group];
    const float4 upstream = reinterpret_cast<const float4 *>(dy)[group];
    const float4 scale = reinterpret_cast<const float4 *>(gamma)[group];
    const float4 g = make_float4(upstream.x * scale.x, upstream.y * scale.y,
                                 upstream.z * scale.z, upstream.w * scale.w);
    sum_g += g.x + g.y + g.z + g.w;
    sum_g_xhat +=
        g.x * ((values.x - mu) * inv_std) + g.y * ((values.y - mu) * inv_std) +
        g.z * ((values.z - mu) * inv_std) + g.w * ((values.w - mu) * inv_std);
  }
  for (std::size_t col = groups * 4 + t; col < features; col += blockDim.x) {
    const float g = dy[col] * gamma[col];
    sum_g += g;
    sum_g_xhat += g * ((x[col] - mu) * inv_std);
  }

  ReduceGradientMeans(sum_g, sum_g_xhat, features, mean_g, mean_g_xhat);
}

__global__ void LayerNormInputGradientsKernel(
    const float *input, const float *gamma, const float *output_gradients,
    const float *mean, const float *inverse_stddev, std::size_t rows,
    std::size_t features, float *input_gradients) {
  const std::size_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }

  const unsigned int t = threadIdx.x;
  const auto offset = row * features;
  const float *x = input + offset;
  const float *dy = output_gradients + offset;
  float *dx = input_gradients + offset;
  const float mu = mean[row];
  const float inv_std = inverse_stddev[row];
  const auto addresses = reinterpret_cast<std::uintptr_t>(x) |
                         reinterpret_cast<std::uintptr_t>(dy) |
                         reinterpret_cast<std::uintptr_t>(gamma) |
                         reinterpret_cast<std::uintptr_t>(dx);
  const std::size_t groups =
      addresses % alignof(float4) == 0 ? features / 4 : 0;

  float mean_g, mean_g_xhat;
  ComputeGradientMeans(x, dy, gamma, features, groups, mu, inv_std, mean_g,
                       mean_g_xhat);
  for (std::size_t group = t; group < groups; group += blockDim.x) {
    const float4 values = reinterpret_cast<const float4 *>(x)[group];
    const float4 upstream = reinterpret_cast<const float4 *>(dy)[group];
    const float4 scale = reinterpret_cast<const float4 *>(gamma)[group];
    reinterpret_cast<float4 *>(dx)[group] =
        make_float4(inv_std * (upstream.x * scale.x - mean_g -
                               ((values.x - mu) * inv_std) * mean_g_xhat),
                    inv_std * (upstream.y * scale.y - mean_g -
                               ((values.y - mu) * inv_std) * mean_g_xhat),
                    inv_std * (upstream.z * scale.z - mean_g -
                               ((values.z - mu) * inv_std) * mean_g_xhat),
                    inv_std * (upstream.w * scale.w - mean_g -
                               ((values.w - mu) * inv_std) * mean_g_xhat));
  }
  for (std::size_t col = groups * 4 + t; col < features; col += blockDim.x) {
    const float xhat = (x[col] - mu) * inv_std;
    dx[col] = inv_std * (dy[col] * gamma[col] - mean_g - xhat * mean_g_xhat);
  }
}

}  // namespace

void LayerNormForward(const float *input, const float *gamma, const float *beta,
                      std::size_t rows, std::size_t features, float epsilon,
                      float *output, float *mean, float *inverse_stddev,
                      CudaStream stream) {
  if (rows == 0 || features == 0) {
    return;
  }

  const int threads = ForwardThreads(features);
  const auto blocks =
      rows < max_forward_blocks_constant ? rows : max_forward_blocks_constant;

  LayerNormForwardKernel<<<blocks, threads, 0,
                           static_cast<cudaStream_t>(stream)>>>(
      input, gamma, beta, rows, features, epsilon, output, mean,
      inverse_stddev);
}

std::size_t LayerNormWorkspaceBytes(std::size_t rows, std::size_t features) {
  const auto tiles = BlocksFor(rows, row_tile_constant);
  const auto parts = tiles < max_parts_constant ? tiles : max_parts_constant;
  return 2 * parts * features * sizeof(float);
}

void LayerNormBackward(const float *input, const float *gamma,
                       const float *output_gradients, const float *mean,
                       const float *inverse_stddev, std::size_t rows,
                       std::size_t features, float *input_gradients,
                       float *gamma_gradients, float *beta_gradients,
                       CudaStream stream, void *workspace,
                       std::size_t workspace_bytes) {
  if (features == 0) {
    return;
  }

  const auto row_tiles = BlocksFor(rows, row_tile_constant);
  const auto parts =
      row_tiles < max_parts_constant ? row_tiles : max_parts_constant;
  const auto required = LayerNormWorkspaceBytes(rows, features);
#ifdef LAB5_BASELINE_ALLOCATIONS
  workspace = nullptr;
#endif
  const bool reuse = workspace && workspace_bytes >= required;
  auto gamma_buffer = AllocateDevice<float>(reuse ? 0 : parts * features);
  auto beta_buffer = AllocateDevice<float>(reuse ? 0 : parts * features);
  auto *partial_gamma =
      reuse ? static_cast<float *>(workspace) : gamma_buffer.get();
  auto *partial_beta =
      reuse ? partial_gamma + parts * features : beta_buffer.get();

  if (rows != 0) {
    const dim3 blocks(BlocksFor(features, feature_tile_constant), parts);
    const dim3 threads(feature_tile_constant, row_tile_constant);
    LayerNormPartialParameterGradientsKernel<<<blocks, threads, 0, stream>>>(
        input, output_gradients, mean, inverse_stddev, rows, features,
        partial_gamma, partial_beta);
    CheckCuda(cudaGetLastError(), "LayerNormPartialParameterGradientsKernel");
  }

  LayerNormParameterGradientsKernel<<<BlocksFor(features,
                                                backward_threads_constant),
                                      backward_threads_constant, 0, stream>>>(
      partial_gamma, partial_beta, parts, features, gamma_gradients,
      beta_gradients);
  CheckCuda(cudaGetLastError(), "LayerNormParameterGradientsKernel");

  if (rows != 0) {
    LayerNormInputGradientsKernel<<<rows, backward_threads_constant, 0,
                                    stream>>>(input, gamma, output_gradients,
                                              mean, inverse_stddev, rows,
                                              features, input_gradients);
    CheckCuda(cudaGetLastError(), "LayerNormInputGradientsKernel");
  }
}

}  // namespace lab5
