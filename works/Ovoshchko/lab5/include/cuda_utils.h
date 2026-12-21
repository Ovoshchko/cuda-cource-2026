#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace lab5 {

inline void CheckCuda(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

template <typename T>
using DeviceBuffer = std::unique_ptr<T, decltype(&cudaFree)>;

// Count is measured in elements of T.
template <typename T>
DeviceBuffer<T> AllocateDevice(std::size_t count) {
  if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
    throw std::length_error("Device buffer size overflows");
  }
  void *data = nullptr;
  if (count != 0) {
    CheckCuda(cudaMalloc(&data, count * sizeof(T)), "cudaMalloc");
  }
  return DeviceBuffer<T>(static_cast<T *>(data), cudaFree);
}

template <typename T>
using PinnedBuffer = std::unique_ptr<T, decltype(&cudaFreeHost)>;

template <typename T>
PinnedBuffer<T> AllocatePinned(std::size_t count) {
  if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
    throw std::length_error("Pinned buffer size overflows");
  }
  void *data = nullptr;
  if (count != 0) {
    CheckCuda(cudaMallocHost(&data, count * sizeof(T)), "cudaMallocHost");
  }
  return PinnedBuffer<T>(static_cast<T *>(data), cudaFreeHost);
}

using CudaStreamHandle = std::unique_ptr<std::remove_pointer_t<cudaStream_t>,
                                         decltype(&cudaStreamDestroy)>;

inline CudaStreamHandle MakeCudaStream() {
  cudaStream_t stream = nullptr;
  CheckCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            "cudaStreamCreateWithFlags");
  return CudaStreamHandle(stream, cudaStreamDestroy);
}

template <typename T>
void CopyCuda(T *destination, const T *source, std::size_t count,
              cudaMemcpyKind direction, cudaStream_t stream) {
  CheckCuda(cudaMemcpyAsync(destination, source, count * sizeof(T), direction,
                            stream),
            "cudaMemcpyAsync");
}

constexpr std::size_t BlocksFor(std::size_t count,
                                std::size_t items_per_block) {
  return count / items_per_block + (count % items_per_block != 0);
}

}  // namespace lab5
