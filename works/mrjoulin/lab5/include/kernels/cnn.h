/**
 * @file cnn.h
 * @brief AlexNet-style network for 32x32 RGB images and 100 classes: five
 * convolution blocks, Linear + LayerNorm + ReLU, Linear + ReLU, Linear,
 * softmax cross-entropy, SGD with momentum.
 *
 * Shapes per sample:
 *   input 3x32x32
 *   conv1 64, 3x3, pad 1, ReLU, pool -> 64x16x16
 *   conv2 192, 5x5, pad 2, ReLU, pool -> 192x8x8
 *   conv3 384, 3x3, pad 1, ReLU      -> 384x8x8
 *   conv4 256, 3x3, pad 1, ReLU      -> 256x8x8
 *   conv5 256, 3x3, pad 1, ReLU, pool -> 256x4x4 = 4096
 *   fc1 4096 -> 512, LayerNorm over the 512 features, ReLU
 *   fc2 512 -> 256, ReLU
 *   fc3 256 -> 100 logits
 */

#ifndef LAB5_KERNELS_CNN_H
#define LAB5_KERNELS_CNN_H

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "kernels/conv.h"
#include "utils/cuda_utils.h"

namespace lab5 {

constexpr int class_count = 100;
constexpr int conv_count = 5;
constexpr ConvSpec conv_specs[conv_count] = {{3, 64, 3, 32, true},
                                             {64, 192, 5, 16, true},
                                             {192, 384, 3, 8, false},
                                             {384, 256, 3, 8, false},
                                             {256, 256, 3, 8, true}};
constexpr int flat_features = 4096;
constexpr int fc1_features = 512;
constexpr int fc2_features = 256;

/** One parameter tensor inside the flat parameter array. */
struct ParamTensor {
  std::string name;
  std::size_t offset;
  std::size_t count;
  int fan_in;  // 0 for the LayerNorm gamma and beta
};

/**
 * Tensors in PyTorch state_dict order: conv1..conv5 weight and bias, fc1,
 * ln (gamma, beta), fc2, fc3. Linear weights are out x in, row-major.
 */
const std::vector<ParamTensor>& ParamTensors();
std::size_t ParamCount();

/**
 * He (Kaiming) uniform weights U(+-sqrt(6 / fan_in)) for the ReLU network,
 * zero biases, gamma = 1, beta = 0. std::mt19937 with the given seed.
 */
std::vector<float> InitParams(std::uint32_t seed);

/** SGD with momentum and weight decay, as torch.optim.SGD. */
struct SgdConfig {
  float momentum = 0.9f;
  float weight_decay = 5e-4f;
};

/**
 * Parameters, gradients, momentum and the buffers of a batch of up to
 * `capacity` samples, and the cuBLAS and cuDNN handles bound to one
 * non-blocking stream. Fully connected activations are row-major
 * n x features, which cuBLAS sees as column-major features x n.
 */
class Cnn {
 public:
  Cnn(int capacity, ConvAlgo algo);
  ~Cnn();

  Cnn(const Cnn&) = delete;
  Cnn& operator=(const Cnn&) = delete;

  cudaStream_t Stream() const { return stream_; }
  int Capacity() const { return capacity_; }
  /** Bytes of device memory the network allocated, workspace included. */
  std::size_t DeviceBytes() const;
  std::size_t WorkspaceBytes() const { return workspace_->Count(); }
  /** cuDNN algorithms of conv1..conv5, space-separated. */
  std::string ConvAlgorithms() const;

  void SetParams(const std::vector<float>& params);
  std::vector<float> Params() const;
  std::vector<float> Grads() const;
  /** Zeroes the momentum buffer. */
  void ResetMomentum();

  /** Activations of the last Forward, for the checks. */
  /** Output of conv block k after the ReLU, before the pool. */
  const float* ConvOutput(int k) const { return conv_y_[k]->Get(); }
  const float* Flat() const { return conv_p_[conv_count - 1]->Get(); }
  const float* Fc1() const { return fc1_.Get(); }
  const float* Norm() const { return norm_.Get(); }
  const float* Relu1() const { return relu1_.Get(); }
  const float* Fc2() const { return fc2_.Get(); }  // after its ReLU
  const float* Logits() const { return logits_.Get(); }
  const float* Probs() const { return probs_.Get(); }
  const int* Predictions() const { return pred_.Get(); }

  /** Logits for n <= capacity samples (NCHW floats). */
  void Forward(const float* d_x, int n);
  /**
   * After Forward: probabilities and predictions, *d_loss = mean
   * cross-entropy over the n samples, *d_correct = number of correct
   * predictions.
   */
  void Loss(const int* d_labels, int n, float* d_loss, float* d_correct);
  /** After Loss: gradients of all parameters. */
  void Backward(const float* d_x, const int* d_labels, int n);
  /** One SGD step with the learning rate read from *d_lr. */
  void Update(const float* d_lr, const SgdConfig& sgd);

 private:
  void SetRows(int n);
  void Gemm(cublasOperation_t trans_a, cublasOperation_t trans_b, int m, int n,
            int k, const float* d_a, const float* d_b, float* d_c, float beta);
  void LinearForward(int tensor, const float* d_x, int n, float* d_y);
  void LinearBackward(int tensor, const float* d_x, const float* d_dy, int n,
                      float* d_dx);
  void Relu(cudnnTensorDescriptor_t desc, const float* d_x, float* d_y);
  void ReluBackward(cudnnTensorDescriptor_t desc, const float* d_y,
                    float* d_dy);
  void ConvBackward(const float* d_x, float* d_grad, float* d_scratch);

  int capacity_ = 0;
  int rows_ = 0;

  cudaStream_t stream_ = nullptr;
  cublasHandle_t cublas_ = nullptr;
  cudnnHandle_t cudnn_ = nullptr;
  cudnnTensorDescriptor_t fc1_desc_ = nullptr;  // rows x 512 x 1 x 1
  cudnnTensorDescriptor_t fc2_desc_ = nullptr;  // rows x 256 x 1 x 1
  cudnnActivationDescriptor_t relu_desc_ = nullptr;
  std::vector<std::unique_ptr<ConvLayer>> convs_;

  DeviceFloats params_;
  DeviceFloats grads_;
  DeviceFloats velocity_;
  std::vector<std::unique_ptr<DeviceFloats>> conv_y_;
  std::vector<std::unique_ptr<DeviceFloats>> conv_p_;
  DeviceFloats fc1_;
  DeviceFloats norm_;
  DeviceFloats mean_;
  DeviceFloats rstd_;
  DeviceFloats relu1_;
  DeviceFloats fc2_;
  DeviceFloats logits_;
  DeviceFloats probs_;
  DeviceFloats row_loss_;
  DeviceFloats correct_;
  DeviceInts pred_;
  DeviceFloats grad_a_;  // ping-pong buffers for activation gradients
  DeviceFloats grad_b_;
  DeviceFloats ones_;
  DeviceFloats partial_;
  std::unique_ptr<DeviceArray<unsigned char>> workspace_;
};

}  // namespace lab5

#endif  // LAB5_KERNELS_CNN_H
