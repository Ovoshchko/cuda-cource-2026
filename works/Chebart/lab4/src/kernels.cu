#include <cstdint>

#include "kernels.h"

namespace {

__device__ unsigned GroupStart() {
  return (blockIdx.x * blockDim.x + threadIdx.x) * floats_per_vector;
}

__device__ bool CanAccessFloat4(const float* ptr, unsigned first,
                                unsigned count) {
  // Срез со смещением может нарушить выравнивание исходного буфера.
  return first < count && count - first >= floats_per_vector &&
         reinterpret_cast<std::uintptr_t>(ptr + first) % alignof(float4) == 0;
}

__device__ float4 LoadGroup(const float* src, unsigned first, unsigned count) {
  if (CanAccessFloat4(src, first, count)) {
    return *reinterpret_cast<const float4*>(src + first);
  }

  // Невыровненные срезы читаются скалярно. Хвост дополняется нулями.
  return make_float4(first < count ? src[first] : 0.0f,
                     first + 1 < count ? src[first + 1] : 0.0f,
                     first + 2 < count ? src[first + 2] : 0.0f,
                     first + 3 < count ? src[first + 3] : 0.0f);
}

__device__ void StoreGroup(float* dst, unsigned first, unsigned count,
                           float4 values) {
  if (CanAccessFloat4(dst, first, count)) {
    *reinterpret_cast<float4*>(dst + first) = values;
    return;
  }

  if (first < count) {
    dst[first] = values.x;
  }
  if (first + 1 < count) {
    dst[first + 1] = values.y;
  }
  if (first + 2 < count) {
    dst[first + 2] = values.z;
  }
  if (first + 3 < count) {
    dst[first + 3] = values.w;
  }
}

}  // namespace

__global__ void MseForward(const float* d_predictions, const float* d_targets,
                           float* d_squared_errors, int n) {
  const unsigned first = GroupStart();
  const float4 predictions = LoadGroup(d_predictions, first, n);
  const float4 targets = LoadGroup(d_targets, first, n);
  const float x = predictions.x - targets.x;
  const float y = predictions.y - targets.y;
  const float z = predictions.z - targets.z;
  const float w = predictions.w - targets.w;

  StoreGroup(d_squared_errors, first, n,
             make_float4(x * x, y * y, z * z, w * w));
}

__global__ void ReduceMse(const float* d_squared_errors, float* d_mse, int n) {
  extern __shared__ float partial[];
  const unsigned lane = threadIdx.x;
  const float4 errors = LoadGroup(d_squared_errors, GroupStart(), n);

  // Потоки за границей батча получают нули и проходят те же барьеры.
  partial[lane] = (errors.x + errors.y) + (errors.z + errors.w);
  __syncthreads();

  for (unsigned stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (lane < stride) {
      partial[lane] += partial[lane + stride];
    }
    __syncthreads();
  }

  if (lane == 0) {
    // Порядок сложения блоков может менять младшие биты FP32.
    atomicAdd(d_mse, partial[0] / n);
  }
}

__global__ void MseBackward(const float* d_predictions, const float* d_targets,
                            float* d_prediction_gradients, int n) {
  const unsigned first = GroupStart();
  const float scale = 2.0f / n;
  const float4 predictions = LoadGroup(d_predictions, first, n);
  const float4 targets = LoadGroup(d_targets, first, n);

  StoreGroup(d_prediction_gradients, first, n,
             make_float4(scale * (predictions.x - targets.x),
                         scale * (predictions.y - targets.y),
                         scale * (predictions.z - targets.z),
                         scale * (predictions.w - targets.w)));
}

__global__ void SgdUpdate(float* d_parameters, const float* d_gradients,
                          float learning_rate, int n) {
  const unsigned first = GroupStart();
  const float4 parameters = LoadGroup(d_parameters, first, n);
  const float4 gradients = LoadGroup(d_gradients, first, n);

  StoreGroup(d_parameters, first, n,
             make_float4(parameters.x - learning_rate * gradients.x,
                         parameters.y - learning_rate * gradients.y,
                         parameters.z - learning_rate * gradients.z,
                         parameters.w - learning_rate * gradients.w));
}
