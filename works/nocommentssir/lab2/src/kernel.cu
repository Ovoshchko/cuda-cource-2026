#include "kernel.cuh"

void Check(cudaError_t status) {
  if (status == cudaSuccess) {
    return;
  }
  std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
  std::exit(EXIT_FAILURE);
}

__global__ void MatMulNaive(float *a, float *b, float *c, int m, int k, int n) {
  size_t x_idx = blockIdx.x * blockDim.x + threadIdx.x;
  size_t y_idx = blockIdx.y * blockDim.y + threadIdx.y;

  if (y_idx < m && x_idx < n) {
    float sum = 0.0f;
    for (int i = 0; i < k; i++) {
      sum += a[k * y_idx + i] * b[i * n + x_idx];
    }
    c[y_idx * n + x_idx] = sum;
  }
}

template <int DIM>
__global__ void MatMulTiled(float *a, float *b, float *c, int m, int k, int n) {
  __shared__ float tile_a[DIM][DIM];
  __shared__ float tile_b[DIM][DIM];
  size_t tx = threadIdx.x;
  size_t ty = threadIdx.y;
  size_t x_idx = blockIdx.x * DIM + tx;
  size_t y_idx = blockIdx.y * DIM + ty;

  int tiles_count = (k + DIM - 1) / DIM;
  float sum = 0.0f;
  for (int i = 0; i < tiles_count; i++) {
    if (y_idx < m && (i * DIM + tx) < k) {
      tile_a[ty][tx] = a[y_idx * k + (i * DIM + tx)];
    } else {
      tile_a[ty][tx] = 0.0f;
    }

    if (x_idx < n && (i * DIM + ty) < k) {
      tile_b[ty][tx] = b[(i * DIM + ty) * n + x_idx];
    } else {
      tile_b[ty][tx] = 0.0f;
    }
    __syncthreads();

    for (int j = 0; j < DIM; j++) {
      sum += tile_a[ty][j] * tile_b[j][tx];
    }
    __syncthreads();
  }

  if (y_idx < m && x_idx < n) {
    c[y_idx * n + x_idx] = sum;
  }
}

template __global__ void MatMulTiled<16>(float *, float *, float *, int, int,
                                         int);
template __global__ void MatMulTiled<32>(float *, float *, float *, int, int,
                                         int);

template <int DIM, int PADD>
__global__ void MatMulTiledConflicted(float *a, float *b, float *c, int m,
                                      int k, int n) {
  __shared__ float tile_a[DIM][DIM + PADD];
  __shared__ float tile_b[DIM][DIM];
  size_t tx = threadIdx.x;
  size_t ty = threadIdx.y;
  size_t x_idx = blockIdx.x * DIM + tx;
  size_t y_idx = blockIdx.y * DIM + ty;

  int tiles_count = (k + DIM - 1) / DIM;
  float sum = 0.0f;
  for (int i = 0; i < tiles_count; i++) {
    if (y_idx < m && (i * DIM + tx) < k) {
      tile_a[tx][ty] = a[y_idx * k + (i * DIM + tx)];
    } else {
      tile_a[tx][ty] = 0.0f;
    }

    if (x_idx < n && (i * DIM + ty) < k) {
      tile_b[ty][tx] = b[(i * DIM + ty) * n + x_idx];
    } else {
      tile_b[ty][tx] = 0.0f;
    }
    __syncthreads();

    for (int j = 0; j < DIM; j++) {
      sum += tile_a[j][ty] * tile_b[j][tx];
    }
    __syncthreads();
  }

  if (y_idx < m && x_idx < n) {
    c[y_idx * n + x_idx] = sum;
  }
}

template __global__ void MatMulTiledConflicted<32, 0>(float *, float *, float *,
                                                      int, int, int);
template __global__ void MatMulTiledConflicted<32, 1>(float *, float *, float *,
                                                      int, int, int);