/**
 * @file reduce.h
 * @brief Sum of a float array on the GPU.
 */

#ifndef LAB5_KERNELS_REDUCE_H
#define LAB5_KERNELS_REDUCE_H

#include <cuda_runtime.h>

namespace lab5 {

constexpr int reduce_block = 256;
/** Upper bound on the first-pass grid, so one block finishes the sum. */
constexpr int reduce_max_blocks = 256;

/** Floats of scratch memory ReduceSum needs for n inputs. */
int ReducePartialCount(int n);

/**
 * Writes scale * (d_in[0] + ... + d_in[n - 1]) to *d_out, n >= 1. When n
 * needs more than one block, each block writes its sum to d_partial and a
 * second one-block launch adds them up, so the result never leaves the GPU.
 */
void ReduceSum(const float* d_in, int n, float scale, float* d_partial,
               float* d_out, cudaStream_t stream);

}  // namespace lab5

#endif  // LAB5_KERNELS_REDUCE_H
