/**
 * @file cuda_utils.cpp
 * @brief Error checks for CUDA, cuBLAS and cuDNN calls.
 */

#include "utils/cuda_utils.h"

// Standard library and project headers.
#include <string>

#include "utils/errors.h"

namespace lab5 {
namespace {

std::string Where(const char* call, const char* file, int line) {
  return std::string(call) + " at " + file + ":" + std::to_string(line);
}

}  // namespace

void CheckCuda(cudaError_t err, const char* call, const char* file, int line) {
  if (err != cudaSuccess) {
    throw RuntimeFailure("CUDA error in " + Where(call, file, line) + ": " +
                         cudaGetErrorString(err));
  }
}

void CheckCublas(cublasStatus_t status, const char* call, const char* file,
                 int line) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw RuntimeFailure("cuBLAS error in " + Where(call, file, line) + ": " +
                         cublasGetStatusString(status));
  }
}

void CheckCudnn(cudnnStatus_t status, const char* call, const char* file,
                int line) {
  if (status != CUDNN_STATUS_SUCCESS) {
    throw RuntimeFailure("cuDNN error in " + Where(call, file, line) + ": " +
                         cudnnGetErrorString(status));
  }
}

}  // namespace lab5
