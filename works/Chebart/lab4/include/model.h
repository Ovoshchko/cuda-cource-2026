#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <cstdint>
#include <vector>

inline constexpr int hidden_size = 16;
inline constexpr int w1_offset = 0;
inline constexpr int b1_offset = w1_offset + hidden_size;
inline constexpr int w2_offset = b1_offset + hidden_size;
inline constexpr int b2_offset = w2_offset + hidden_size;
inline constexpr int parameter_count = b2_offset + 1;

struct LinearLayer {
  int input_size;
  int output_size;
  int descriptor_batch_size = 0;
  cudnnTensorDescriptor_t tensor = nullptr;
  cudnnTensorDescriptor_t bias = nullptr;
  const float* d_parameters = nullptr;
  float* d_gradients = nullptr;

  void Forward(cublasHandle_t cublas, cudnnHandle_t cudnn,
               const float* d_inputs, float* d_output, int batch_size);
  void Backward(cublasHandle_t cublas, const float* d_inputs,
                const float* d_output_gradients, const float* d_ones,
                float* d_input_gradients, int batch_size) const;
};

struct TanhLayer {
  cudnnActivationDescriptor_t descriptor = nullptr;

  void Forward(cudnnHandle_t cudnn, cudnnTensorDescriptor_t tensor,
               const float* d_z, float* d_h) const;
  void Backward(cudnnHandle_t cudnn, cudnnTensorDescriptor_t tensor,
                const float* d_z, const float* d_h, const float* d_dh,
                float* d_dz) const;
};

struct Mlp {
  cudaStream_t stream = nullptr;
  cublasHandle_t cublas = nullptr;
  cudnnHandle_t cudnn = nullptr;
  LinearLayer hidden{1, hidden_size};
  TanhLayer activation;
  LinearLayer output{hidden_size, 1};

  float* d_parameters = nullptr;
  float* d_gradients = nullptr;
  float* d_z = nullptr;
  float* d_h = nullptr;
  float* d_predictions = nullptr;
  float* d_dh = nullptr;
  float* d_dz = nullptr;
  float* d_ones = nullptr;

  const float* Forward(const float* d_inputs, int batch_size);
  void Backward(const float* d_inputs, const float* d_prediction_gradients,
                int batch_size) const;
};

std::vector<float> InitializeParameters(std::uint32_t seed);
void PrepareModel(Mlp& model, int batch_capacity, bool training);
void ReleaseModel(Mlp& model);
void SgdStep(const Mlp& model, float learning_rate, bool split);
