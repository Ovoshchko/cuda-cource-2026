#pragma once

#include <cuda_runtime.h>

inline constexpr int floats_per_vector = sizeof(float4) / sizeof(float);

__global__ void MseForward(const float* d_predictions, const float* d_targets,
                           float* d_squared_errors, int n);
__global__ void ReduceMse(const float* d_squared_errors, float* d_mse, int n);
__global__ void MseBackward(const float* d_predictions, const float* d_targets,
                            float* d_prediction_gradients, int n);
__global__ void SgdUpdate(float* d_parameters, const float* d_gradients,
                          float learning_rate, int n);
