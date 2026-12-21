/**
 * @file reduce.cu
 * @brief Two-pass sum reduction: block sums, then one block over them.
 */

#include "kernels/reduce.h"

// Standard library and project headers.
#include <algorithm>

#include "kernels/warp.h"
#include "utils/cuda_utils.h"

namespace lab5 {
namespace {

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------

// Sum over the block, valid in thread 0. Every thread of the block must call
// it.
__device__ float BlockSum(float value) {
  __shared__ float warp_sums[reduce_block / warp_size];
  const int lane = threadIdx.x % warp_size;
  const int warp = threadIdx.x / warp_size;
  value = WarpSum(value);
  if (lane == 0) {
    warp_sums[warp] = value;
  }
  __syncthreads();
  value = threadIdx.x < reduce_block / warp_size ? warp_sums[lane] : 0.0f;
  return warp == 0 ? WarpSum(value) : 0.0f;
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

// Grid-stride sum: block b writes scale * (its share of the sum) to out[b].
__global__ void __launch_bounds__(reduce_block)
    SumKernel(const float* __restrict__ in, int n, float scale,
              float* __restrict__ out) {
  float sum = 0.0f;
  for (int i = blockIdx.x * reduce_block + threadIdx.x; i < n;
       i += gridDim.x * reduce_block) {
    sum += in[i];
  }
  sum = BlockSum(sum);
  if (threadIdx.x == 0) {
    out[blockIdx.x] = scale * sum;
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Host launchers
// ---------------------------------------------------------------------------

int ReducePartialCount(int n) {
  return std::min((n + reduce_block - 1) / reduce_block, reduce_max_blocks);
}

void ReduceSum(const float* d_in, int n, float scale, float* d_partial,
               float* d_out, cudaStream_t stream) {
  const int blocks = ReducePartialCount(n);
  if (blocks == 1) {
    SumKernel<<<1, reduce_block, 0, stream>>>(d_in, n, scale, d_out);
  } else {
    SumKernel<<<blocks, reduce_block, 0, stream>>>(d_in, n, 1.0f, d_partial);
    SumKernel<<<1, reduce_block, 0, stream>>>(d_partial, blocks, scale, d_out);
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace lab5
