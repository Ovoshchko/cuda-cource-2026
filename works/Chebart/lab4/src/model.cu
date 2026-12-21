#include <cmath>
#include <random>

#include "kernels.h"
#include "model.h"
#include "utils.h"

namespace {

void SetShape(cudnnTensorDescriptor_t tensor, int batch_size, int channels) {
  CheckCudnn(
      cudnnSetTensor4dDescriptor(tensor, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
                                 batch_size, channels, 1, 1),
      "set tensor shape");
}

void PrepareLinear(LinearLayer& layer) {
  CheckCudnn(cudnnCreateTensorDescriptor(&layer.tensor), "create layer tensor");
  CheckCudnn(cudnnCreateTensorDescriptor(&layer.bias), "create bias tensor");
  SetShape(layer.bias, 1, layer.output_size);
}

void ReleaseLinear(const LinearLayer& layer) {
  if (layer.bias != nullptr) {
    cudnnDestroyTensorDescriptor(layer.bias);
  }
  if (layer.tensor != nullptr) {
    cudnnDestroyTensorDescriptor(layer.tensor);
  }
}

}  // namespace

std::vector<float> InitializeParameters(std::uint32_t seed) {
  std::mt19937 random(seed);
  const float limit = std::sqrt(6.0f / (hidden_size + 1));
  std::uniform_real_distribution<float> weight(-limit, limit);
  std::vector<float> h_parameters(parameter_count, 0.0f);
  for (int idx = 0; idx < hidden_size; ++idx) {
    h_parameters[w1_offset + idx] = weight(random);
  }
  for (int idx = 0; idx < hidden_size; ++idx) {
    h_parameters[w2_offset + idx] = weight(random);
  }
  return h_parameters;
}

void PrepareModel(Mlp& model, int batch_capacity, bool training) {
  CheckCuda(cudaStreamCreateWithFlags(&model.stream, cudaStreamNonBlocking),
            "create training stream");
  CheckCublas(cublasCreate(&model.cublas), "create cuBLAS handle");
  CheckCublas(cublasSetStream(model.cublas, model.stream), "set cuBLAS stream");
  CheckCudnn(cudnnCreate(&model.cudnn), "create cuDNN handle");
  CheckCudnn(cudnnSetStream(model.cudnn, model.stream), "set cuDNN stream");

  CheckCudnn(cudnnCreateActivationDescriptor(&model.activation.descriptor),
             "create activation");
  CheckCudnn(cudnnSetActivationDescriptor(model.activation.descriptor,
                                          CUDNN_ACTIVATION_TANH,
                                          CUDNN_PROPAGATE_NAN, 0.0),
             "configure tanh");
  PrepareLinear(model.hidden);
  PrepareLinear(model.output);

  const std::size_t batch_bytes = batch_capacity * sizeof(float);
  const std::size_t hidden_bytes = hidden_size * batch_bytes;
  CheckCuda(cudaMalloc(&model.d_parameters, parameter_count * sizeof(float)),
            "allocate parameters");
  model.hidden.d_parameters = model.d_parameters + w1_offset;
  model.output.d_parameters = model.d_parameters + w2_offset;
  CheckCuda(cudaMalloc(&model.d_z, hidden_bytes), "allocate preactivations");
  CheckCuda(cudaMalloc(&model.d_h, hidden_bytes), "allocate activations");
  CheckCuda(cudaMalloc(&model.d_predictions, batch_bytes),
            "allocate predictions");

  if (training) {
    CheckCuda(cudaMalloc(&model.d_gradients, parameter_count * sizeof(float)),
              "allocate parameter gradients");
    model.hidden.d_gradients = model.d_gradients + w1_offset;
    model.output.d_gradients = model.d_gradients + w2_offset;
    CheckCuda(cudaMalloc(&model.d_dh, hidden_bytes), "allocate dh");
    CheckCuda(cudaMalloc(&model.d_dz, hidden_bytes), "allocate dz");
    CheckCuda(cudaMalloc(&model.d_ones, batch_bytes), "allocate ones");
    const std::vector<float> h_ones(batch_capacity, 1.0f);
    CheckCuda(cudaMemcpyAsync(model.d_ones, h_ones.data(), batch_bytes,
                              cudaMemcpyHostToDevice, model.stream),
              "upload ones");
    CheckCuda(cudaStreamSynchronize(model.stream), "wait for ones");
  }
}

void ReleaseModel(Mlp& model) {
  if (model.stream == nullptr) {
    return;
  }

  cudaStreamSynchronize(model.stream);
  cudaFree(model.d_ones);
  cudaFree(model.d_dz);
  cudaFree(model.d_dh);
  cudaFree(model.d_predictions);
  cudaFree(model.d_h);
  cudaFree(model.d_z);
  cudaFree(model.d_gradients);
  cudaFree(model.d_parameters);

  ReleaseLinear(model.output);
  ReleaseLinear(model.hidden);
  if (model.activation.descriptor != nullptr) {
    cudnnDestroyActivationDescriptor(model.activation.descriptor);
  }
  if (model.cudnn != nullptr) {
    cudnnDestroy(model.cudnn);
  }
  if (model.cublas != nullptr) {
    cublasDestroy(model.cublas);
  }
  cudaStreamDestroy(model.stream);
  model = {};
}

void LinearLayer::Forward(cublasHandle_t cublas, cudnnHandle_t cudnn,
                          const float* d_inputs, float* d_output,
                          int batch_size) {
  if (descriptor_batch_size != batch_size) {
    SetShape(tensor, batch_size, output_size);
    descriptor_batch_size = batch_size;
  }

  const float one = 1.0f;
  const float zero = 0.0f;
  const float* d_bias = d_parameters + input_size * output_size;
  // Столбец cuBLAS и пример NCHW имеют одинаковую раскладку.
  CheckCublas(
      cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, output_size, batch_size,
                  input_size, &one, d_parameters, output_size, d_inputs,
                  input_size, &zero, d_output, output_size),
      "linear product");
  CheckCudnn(cudnnAddTensor(cudnn, &one, bias, d_bias, &one, tensor, d_output),
             "linear bias");
}

void LinearLayer::Backward(cublasHandle_t cublas, const float* d_inputs,
                           const float* d_output_gradients, const float* d_ones,
                           float* d_input_gradients, int batch_size) const {
  const float one = 1.0f;
  const float zero = 0.0f;
  float* d_bias_gradients = d_gradients + input_size * output_size;
  CheckCublas(
      cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, output_size, input_size,
                  batch_size, &one, d_output_gradients, output_size, d_inputs,
                  input_size, &zero, d_gradients, output_size),
      "linear weight gradient");
  // MSE уже нормировал градиент, поэтому GEMV только суммирует столбцы.
  CheckCublas(cublasSgemv(cublas, CUBLAS_OP_N, output_size, batch_size, &one,
                          d_output_gradients, output_size, d_ones, 1, &zero,
                          d_bias_gradients, 1),
              "linear bias gradient");
  if (d_input_gradients != nullptr) {
    CheckCublas(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, input_size,
                            batch_size, output_size, &one, d_parameters,
                            output_size, d_output_gradients, output_size, &zero,
                            d_input_gradients, input_size),
                "linear input gradient");
  }
}

void TanhLayer::Forward(cudnnHandle_t cudnn, cudnnTensorDescriptor_t tensor,
                        const float* d_z, float* d_h) const {
  const float one = 1.0f;
  const float zero = 0.0f;
  CheckCudnn(cudnnActivationForward(cudnn, descriptor, &one, tensor, d_z, &zero,
                                    tensor, d_h),
             "tanh forward");
}

void TanhLayer::Backward(cudnnHandle_t cudnn, cudnnTensorDescriptor_t tensor,
                         const float* d_z, const float* d_h, const float* d_dh,
                         float* d_dz) const {
  const float one = 1.0f;
  const float zero = 0.0f;
  CheckCudnn(
      cudnnActivationBackward(cudnn, descriptor, &one, tensor, d_h, tensor,
                              d_dh, tensor, d_z, &zero, tensor, d_dz),
      "tanh backward");
}

const float* Mlp::Forward(const float* d_inputs, int batch_size) {
  hidden.Forward(cublas, cudnn, d_inputs, d_z, batch_size);
  activation.Forward(cudnn, hidden.tensor, d_z, d_h);
  output.Forward(cublas, cudnn, d_h, d_predictions, batch_size);
  return d_predictions;
}

void Mlp::Backward(const float* d_inputs, const float* d_prediction_gradients,
                   int batch_size) const {
  output.Backward(cublas, d_h, d_prediction_gradients, d_ones, d_dh,
                  batch_size);
  activation.Backward(cudnn, hidden.tensor, d_z, d_h, d_dh, d_dz);
  hidden.Backward(cublas, d_inputs, d_dz, d_ones, nullptr, batch_size);
}

void SgdStep(const Mlp& model, float learning_rate, bool split) {
  if (split) {
    SgdUpdate<<<1, hidden_size, 0, model.stream>>>(
        model.d_parameters + w1_offset, model.d_gradients + w1_offset,
        learning_rate, hidden_size);
    SgdUpdate<<<1, hidden_size, 0, model.stream>>>(
        model.d_parameters + b1_offset, model.d_gradients + b1_offset,
        learning_rate, hidden_size);
    SgdUpdate<<<1, hidden_size, 0, model.stream>>>(
        model.d_parameters + w2_offset, model.d_gradients + w2_offset,
        learning_rate, hidden_size);
    SgdUpdate<<<1, 1, 0, model.stream>>>(model.d_parameters + b2_offset,
                                         model.d_gradients + b2_offset,
                                         learning_rate, 1);
  } else {
    constexpr int sgd_block_size = 64;
    SgdUpdate<<<1, sgd_block_size, 0, model.stream>>>(
        model.d_parameters, model.d_gradients, learning_rate, parameter_count);
  }
  CheckCuda(cudaGetLastError(), "launch SGD");
}
