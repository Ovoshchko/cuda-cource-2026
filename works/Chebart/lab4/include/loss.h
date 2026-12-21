#pragma once

#include <cuda_runtime.h>

int NumBlocksForFloat4(int n, int block_size);

struct MseLoss {
  float* d_squared_errors = nullptr;
  float* d_prediction_gradients = nullptr;

  void Forward(const float* d_predictions, const float* d_targets, float* d_mse,
               int batch_size, int block_size, cudaStream_t stream) const;
  const float* Backward(const float* d_predictions, const float* d_targets,
                        int batch_size, int block_size,
                        cudaStream_t stream) const;
};
