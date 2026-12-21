/**
 * @file warp.h
 * @brief Warp-level sum shared by the reduction, LayerNorm, softmax and scan
 * kernels. Include from .cu files only.
 */

#ifndef LAB5_KERNELS_WARP_H
#define LAB5_KERNELS_WARP_H

#include <cuda_runtime.h>

namespace lab5 {

inline constexpr int warp_size = 32;
inline constexpr unsigned int full_mask = 0xffffffffu;

/** Sum over the 32 lanes, valid in every lane. */
__device__ inline float WarpSum(float value) {
  for (int offset = warp_size / 2; offset > 0; offset /= 2) {
    value += __shfl_xor_sync(full_mask, value, offset);
  }
  return value;
}

}  // namespace lab5

#endif  // LAB5_KERNELS_WARP_H
