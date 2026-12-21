/**
 * @file softmax.cu
 * @brief Softmax cross-entropy: one warp per row forward, a Map kernel for
 * the backward pass.
 */

#include "kernels/softmax.h"

// Standard library and project headers.
#include <cfloat>
#include <cstddef>

#include "kernels/warp.h"
#include "utils/cuda_utils.h"

namespace lab5 {
namespace {

constexpr int softmax_block = 256;
constexpr int rows_per_block = softmax_block / warp_size;
constexpr int map_block = 256;

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------

struct MaxAt {
  float value;
  int index;
};

// Maximum over the warp and its index, valid in every lane; on ties the
// smaller index wins, as in a sequential scan for the first maximum.
__device__ MaxAt WarpArgMax(float value, int index) {
  for (int offset = warp_size / 2; offset > 0; offset /= 2) {
    const float other = __shfl_xor_sync(full_mask, value, offset);
    const int other_index = __shfl_xor_sync(full_mask, index, offset);
    if (other > value || (other == value && other_index < index)) {
      value = other;
      index = other_index;
    }
  }
  return {value, index};
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(softmax_block) SoftmaxCrossEntropyKernel(
    const float* __restrict__ logits, const int* __restrict__ labels, int n,
    int classes, float* __restrict__ probs, float* __restrict__ row_loss,
    int* __restrict__ pred, float* __restrict__ correct) {
  const int row = blockIdx.x * rows_per_block + threadIdx.x / warp_size;
  const int lane = threadIdx.x % warp_size;
  if (row >= n) {
    return;
  }
  const std::size_t base = static_cast<std::size_t>(row) * classes;
  float best = -FLT_MAX;
  int best_index = classes;
  for (int j = lane; j < classes; j += warp_size) {
    if (logits[base + j] > best) {
      best = logits[base + j];
      best_index = j;
    }
  }
  // All-NaN logits leave no maximum; class 0 keeps the output in range.
  const MaxAt top = WarpArgMax(best, best_index);
  const int arg = top.index < classes ? top.index : 0;
  const float m = top.value;
  float sum = 0.0f;
  for (int j = lane; j < classes; j += warp_size) {
    sum += expf(logits[base + j] - m);
  }
  const float lse = m + logf(WarpSum(sum));
  for (int j = lane; j < classes; j += warp_size) {
    probs[base + j] = expf(logits[base + j] - lse);
  }
  if (lane == 0) {
    const int label = labels[row];
    row_loss[row] = lse - logits[base + label];
    pred[row] = arg;
    correct[row] = arg == label ? 1.0f : 0.0f;
  }
}

__global__ void SoftmaxBackwardKernel(const float* __restrict__ probs,
                                      const int* __restrict__ labels, int n,
                                      int classes, float inv_n,
                                      float* __restrict__ dlogits) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(n) * classes) {
    return;
  }
  const int row = static_cast<int>(i / classes);
  const int j = static_cast<int>(i % classes);
  const float target = j == labels[row] ? 1.0f : 0.0f;
  dlogits[i] = (probs[i] - target) * inv_n;
}

}  // namespace

// ---------------------------------------------------------------------------
// Host launchers
// ---------------------------------------------------------------------------

void SoftmaxCrossEntropy(const float* d_logits, const int* d_labels, int n,
                         int classes, float* d_probs, float* d_row_loss,
                         int* d_pred, float* d_correct, cudaStream_t stream) {
  const int grid = (n + rows_per_block - 1) / rows_per_block;
  SoftmaxCrossEntropyKernel<<<grid, softmax_block, 0, stream>>>(
      d_logits, d_labels, n, classes, d_probs, d_row_loss, d_pred, d_correct);
  CUDA_CHECK(cudaGetLastError());
}

void SoftmaxCrossEntropyBackward(const float* d_probs, const int* d_labels,
                                 int n, int classes, float* d_dlogits,
                                 cudaStream_t stream) {
  const int total = n * classes;
  const int grid = (total + map_block - 1) / map_block;
  SoftmaxBackwardKernel<<<grid, map_block, 0, stream>>>(
      d_probs, d_labels, n, classes, 1.0f / static_cast<float>(n), d_dlogits);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace lab5
