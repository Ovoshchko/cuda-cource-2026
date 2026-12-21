#include <algorithm>
#include <cstddef>
#include <stdexcept>

#include "cuda_buffer.h"
#include "kernels.h"

namespace {

using Index = std::size_t;

__global__ void NaiveKernel(const float* a, const float* b, float* c, Index m,
                            Index k, Index n) {
  const Index col = Index{blockIdx.x} * blockDim.x + threadIdx.x;
  if (col >= n) {
    return;
  }
  const Index row_step = Index{gridDim.y} * blockDim.y;
  for (Index row = Index{blockIdx.y} * blockDim.y + threadIdx.y; row < m;
       row += row_step) {
    float sum = 0.0f;
    for (Index inner = 0; inner < k; ++inner) {
      sum = fmaf(a[row * k + inner], b[inner * n + col], sum);
    }
    c[row * n + col] = sum;
  }
}

template <int tile>
__global__ void TiledKernel(const float* a, const float* b, float* c, Index m,
                            Index k, Index n) {
  __shared__ float a_tile[tile][tile];
  __shared__ float b_tile[tile][tile];
  const unsigned tx = threadIdx.x;
  const unsigned ty = threadIdx.y;
  const Index col = Index{blockIdx.x} * tile + tx;
  const Index row_step = Index{gridDim.y} * tile;
  for (Index row_base = Index{blockIdx.y} * tile; row_base < m;
       row_base += row_step) {
    const Index row = row_base + ty;
    float sum = 0.0f;
    for (Index base = 0; base < k; base += tile) {
      const Index a_col = base + tx;
      const Index b_row = base + ty;
      a_tile[ty][tx] = row < m && a_col < k ? a[row * k + a_col] : 0.0f;
      b_tile[ty][tx] = b_row < k && col < n ? b[b_row * n + col] : 0.0f;
      __syncthreads();
      for (int inner = 0; inner < tile; ++inner) {
        sum = fmaf(a_tile[ty][inner], b_tile[inner][tx], sum);
      }
      __syncthreads();
    }
    if (row < m && col < n) {
      c[row * n + col] = sum;
    }
  }
}

using Kernel = void (*)(const float*, const float*, float*, Index, Index,
                        Index);

Kernel SelectKernel(Mode mode, int tile) {
  if (!SupportedTile(tile)) {
    throw std::invalid_argument("Unsupported tile size");
  }
  if (mode == Mode::naive) {
    return NaiveKernel;
  }
  switch (tile) {
    case 8:
      return TiledKernel<8>;
    case 16:
      return TiledKernel<16>;
    default:
      return TiledKernel<32>;
  }
}

}  // namespace

void LaunchMatmul(const float* a, const float* b, float* c, Shape shape,
                  Mode mode, int tile) {
  if (!SupportedTile(tile)) {
    throw std::invalid_argument("Unsupported tile size");
  }
  const dim3 threads(tile, tile);
  const unsigned cols = (shape.n - 1) / tile + 1;
  const unsigned rows = std::min((shape.m - 1) / tile + 1, 65535);
  const dim3 blocks(cols, rows);
  if (mode == Mode::naive) {
    NaiveKernel<<<blocks, threads>>>(a, b, c, shape.m, shape.k, shape.n);
  } else if (tile == 8) {
    TiledKernel<8><<<blocks, threads>>>(a, b, c, shape.m, shape.k, shape.n);
  } else if (tile == 16) {
    TiledKernel<16><<<blocks, threads>>>(a, b, c, shape.m, shape.k, shape.n);
  } else {
    TiledKernel<32><<<blocks, threads>>>(a, b, c, shape.m, shape.k, shape.n);
  }
  CheckCuda(cudaGetLastError(), "matrix multiply launch");
}

cudaFuncAttributes MatmulAttributes(Mode mode, int tile) {
  cudaFuncAttributes attributes{};
  CheckCuda(cudaFuncGetAttributes(&attributes, SelectKernel(mode, tile)),
            "cudaFuncGetAttributes");
  return attributes;
}
