#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <memory>

#include "cuda_check.h"

using HostBuffer = std::unique_ptr<float, decltype(&cudaFreeHost)>;
using DeviceBuffer = std::unique_ptr<float, decltype(&cudaFree)>;

inline HostBuffer AllocateHost(std::size_t bytes) {
  void *data = nullptr;
  CUDA_CHECK(cudaMallocHost(&data, bytes));
  return HostBuffer(static_cast<float *>(data), cudaFreeHost);
}

inline DeviceBuffer AllocateDevice(std::size_t bytes) {
  void *data = nullptr;
  CUDA_CHECK(cudaMalloc(&data, bytes));
  return DeviceBuffer(static_cast<float *>(data), cudaFree);
}
