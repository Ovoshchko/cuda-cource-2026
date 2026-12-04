#pragma once

#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <stdexcept>
#include <string>

inline void CheckCuda(cudaError_t status, const char *call) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(call) + ": " +
                             cudaGetErrorString(status));
  }
}

inline void CheckCublas(cublasStatus_t status, const char *call) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(call) + ": cuBLAS status " +
                             std::to_string(status));
  }
}

#define CUDA_CHECK(call) ::CheckCuda((call), #call)
#define CUBLAS_CHECK(call) ::CheckCublas((call), #call)
