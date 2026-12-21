#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>

inline void CheckCuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

class DeviceBuffer {
 public:
  explicit DeviceBuffer(std::size_t count) : bytes_(count * sizeof(float)) {
    void* memory = nullptr;
    CheckCuda(cudaMalloc(&memory, bytes_), "cudaMalloc");
    data_ = static_cast<float*>(memory);
  }

  ~DeviceBuffer() { cudaFree(data_); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  float* Data() const { return data_; }

  void Upload(const float* host) const {
    CheckCuda(cudaMemcpy(data_, host, bytes_, cudaMemcpyHostToDevice), "H2D");
  }

  void Download(float* host) const {
    CheckCuda(cudaMemcpy(host, data_, bytes_, cudaMemcpyDeviceToHost), "D2H");
  }

 private:
  std::size_t bytes_;
  float* data_;
};
