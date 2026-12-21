/**
 * @file cnn.cu
 * @brief The network: parameter layout and init, forward and backward over
 * cuDNN convolution blocks, cuBLAS linear layers, own LayerNorm and softmax
 * cross-entropy, own Reduce for the batch loss and an own SGD kernel.
 */

#include "kernels/cnn.h"

// Standard library and the remaining project headers.
#include <algorithm>
#include <cmath>
#include <random>
#include <utility>

#include "kernels/batch.h"
#include "kernels/layer_norm.h"
#include "kernels/reduce.h"
#include "kernels/softmax.h"

namespace lab5 {
namespace {

constexpr int map_block = 256;
// Indices into ParamTensors().
constexpr int fc1_weight = 2 * conv_count;
constexpr int ln_gamma = fc1_weight + 2;
constexpr int ln_beta = ln_gamma + 1;
constexpr int fc2_weight = ln_gamma + 2;
constexpr int fc3_weight = fc2_weight + 2;

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

// torch.optim.SGD with momentum m and weight decay wd (no dampening):
// v = m v + (g + wd p), p -= lr v.
__global__ void SgdMomentumKernel(float* __restrict__ params,
                                  const float* __restrict__ grads,
                                  float* __restrict__ velocity, int n,
                                  const float* __restrict__ lr, float momentum,
                                  float weight_decay) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const float v =
        momentum * velocity[i] + grads[i] + weight_decay * params[i];
    velocity[i] = v;
    params[i] -= *lr * v;
  }
}

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------

std::vector<ParamTensor> BuildTensors() {
  std::vector<ParamTensor> tensors;
  std::size_t offset = 0;
  auto add = [&](const std::string& name, std::size_t count, int fan_in) {
    tensors.push_back({name, offset, count, fan_in});
    offset += count;
  };
  for (int k = 0; k < conv_count; ++k) {
    const ConvSpec& spec = conv_specs[k];
    const std::string name = "conv" + std::to_string(k + 1);
    const int fan_in = spec.in_channels * spec.kernel * spec.kernel;
    add(name + ".weight", spec.WeightCount(), fan_in);
    add(name + ".bias", spec.out_channels, fan_in);
  }
  add("fc1.weight", std::size_t{flat_features} * fc1_features, flat_features);
  add("fc1.bias", fc1_features, flat_features);
  add("ln.weight", fc1_features, 0);
  add("ln.bias", fc1_features, 0);
  add("fc2.weight", std::size_t{fc1_features} * fc2_features, fc1_features);
  add("fc2.bias", fc2_features, fc1_features);
  add("fc3.weight", std::size_t{fc2_features} * class_count, fc2_features);
  add("fc3.bias", class_count, fc2_features);
  return tensors;
}

cudnnTensorDescriptor_t CreateRows(int n, int features) {
  cudnnTensorDescriptor_t desc = nullptr;
  CUDNN_CHECK(cudnnCreateTensorDescriptor(&desc));
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(desc, CUDNN_TENSOR_NCHW,
                                         CUDNN_DATA_FLOAT, n, features, 1, 1));
  return desc;
}

std::unique_ptr<DeviceFloats> Floats(int capacity, int per_sample) {
  return std::make_unique<DeviceFloats>(static_cast<std::size_t>(capacity) *
                                        per_sample);
}

// Largest activation of one sample: the size of the gradient buffers.
int MaxActivation() {
  int size = image_bytes;
  for (const ConvSpec& spec : conv_specs) {
    size = std::max(size, spec.ConvOutput());
  }
  return size;
}

}  // namespace

const std::vector<ParamTensor>& ParamTensors() {
  static const std::vector<ParamTensor> tensors = BuildTensors();
  return tensors;
}

std::size_t ParamCount() {
  const ParamTensor& last = ParamTensors().back();
  return last.offset + last.count;
}

std::vector<float> InitParams(std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<float> params(ParamCount(), 0.0f);
  for (const ParamTensor& tensor : ParamTensors()) {
    if (tensor.name == "ln.weight") {
      std::fill_n(params.begin() + tensor.offset, tensor.count, 1.0f);
    } else if (tensor.name.find(".weight") != std::string::npos) {
      const float limit = std::sqrt(6.0f / static_cast<float>(tensor.fan_in));
      std::uniform_real_distribution<float> dist(-limit, limit);
      for (std::size_t i = 0; i < tensor.count; ++i) {
        params[tensor.offset + i] = dist(rng);
      }
    }
  }
  return params;
}

// ---------------------------------------------------------------------------
// Cnn: setup
// ---------------------------------------------------------------------------

Cnn::Cnn(int capacity, ConvAlgo algo)
    : capacity_(capacity),
      rows_(capacity),
      params_(ParamCount()),
      grads_(ParamCount()),
      velocity_(ParamCount()),
      fc1_(static_cast<std::size_t>(capacity) * fc1_features),
      norm_(static_cast<std::size_t>(capacity) * fc1_features),
      mean_(capacity),
      rstd_(capacity),
      relu1_(static_cast<std::size_t>(capacity) * fc1_features),
      fc2_(static_cast<std::size_t>(capacity) * fc2_features),
      logits_(static_cast<std::size_t>(capacity) * class_count),
      probs_(static_cast<std::size_t>(capacity) * class_count),
      row_loss_(capacity),
      correct_(capacity),
      pred_(capacity),
      grad_a_(static_cast<std::size_t>(capacity) * MaxActivation()),
      grad_b_(static_cast<std::size_t>(capacity) * MaxActivation()),
      ones_(capacity),
      partial_(ReducePartialCount(capacity)) {
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
  CUBLAS_CHECK(cublasCreate(&cublas_));
  CUBLAS_CHECK(cublasSetStream(cublas_, stream_));
  CUDNN_CHECK(cudnnCreate(&cudnn_));
  CUDNN_CHECK(cudnnSetStream(cudnn_, stream_));
  fc1_desc_ = CreateRows(capacity, fc1_features);
  fc2_desc_ = CreateRows(capacity, fc2_features);
  CUDNN_CHECK(cudnnCreateActivationDescriptor(&relu_desc_));
  CUDNN_CHECK(cudnnSetActivationDescriptor(relu_desc_, CUDNN_ACTIVATION_RELU,
                                           CUDNN_NOT_PROPAGATE_NAN, 0.0));
  std::size_t workspace = 0;
  for (const ConvSpec& spec : conv_specs) {
    convs_.push_back(std::make_unique<ConvLayer>(cudnn_, spec, capacity, algo));
    workspace = std::max(workspace, convs_.back()->WorkspaceBytes());
    conv_y_.push_back(Floats(capacity, spec.ConvOutput()));
    conv_p_.push_back(spec.pool ? Floats(capacity, spec.Output()) : nullptr);
  }
  workspace_ = std::make_unique<DeviceArray<unsigned char>>(workspace);
  ones_.CopyFromHost(std::vector<float>(capacity, 1.0f), stream_);
  ResetMomentum();
}

Cnn::~Cnn() {
  convs_.clear();
  cudnnDestroyActivationDescriptor(relu_desc_);
  cudnnDestroyTensorDescriptor(fc2_desc_);
  cudnnDestroyTensorDescriptor(fc1_desc_);
  cudnnDestroy(cudnn_);
  cublasDestroy(cublas_);
  cudaStreamDestroy(stream_);
}

std::size_t Cnn::DeviceBytes() const {
  std::size_t floats =
      3 * ParamCount() + fc1_.Count() + norm_.Count() + mean_.Count() +
      rstd_.Count() + relu1_.Count() + fc2_.Count() + logits_.Count() +
      probs_.Count() + row_loss_.Count() + correct_.Count() + pred_.Count() +
      grad_a_.Count() + grad_b_.Count() + ones_.Count() + partial_.Count();
  for (int k = 0; k < conv_count; ++k) {
    floats += conv_y_[k]->Count() + (conv_p_[k] ? conv_p_[k]->Count() : 0);
  }
  return floats * sizeof(float) + workspace_->Count();
}

std::string Cnn::ConvAlgorithms() const {
  std::string names;
  for (const auto& conv : convs_) {
    names += (names.empty() ? "" : " ") + conv->AlgorithmNames();
  }
  return names;
}

void Cnn::SetParams(const std::vector<float>& params) {
  params_.CopyFromHost(params, stream_);
}

std::vector<float> Cnn::Params() const {
  return params_.CopyToHost(ParamCount(), stream_);
}

std::vector<float> Cnn::Grads() const {
  return grads_.CopyToHost(ParamCount(), stream_);
}

void Cnn::ResetMomentum() {
  CUDA_CHECK(cudaMemsetAsync(velocity_.Get(), 0, ParamCount() * sizeof(float),
                             stream_));
}

// Descriptors carry the batch size; the last, incomplete batch changes it.
void Cnn::SetRows(int n) {
  if (n == rows_) {
    return;
  }
  for (const auto& conv : convs_) {
    conv->SetRows(n);
  }
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(
      fc1_desc_, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, n, fc1_features, 1, 1));
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(
      fc2_desc_, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, n, fc2_features, 1, 1));
  rows_ = n;
}

// ---------------------------------------------------------------------------
// Cnn: layers
// ---------------------------------------------------------------------------

// Column-major C = op(A) op(B) + beta C with leading dimensions equal to the
// row counts of the stored matrices.
void Cnn::Gemm(cublasOperation_t trans_a, cublasOperation_t trans_b, int m,
               int n, int k, const float* d_a, const float* d_b, float* d_c,
               float beta) {
  const float one = 1.0f;
  const int lda = trans_a == CUBLAS_OP_N ? m : k;
  const int ldb = trans_b == CUBLAS_OP_N ? k : n;
  CUBLAS_CHECK(cublasSgemm(cublas_, trans_a, trans_b, m, n, k, &one, d_a, lda,
                           d_b, ldb, &beta, d_c, m));
}

// y (out x n) = W x + b 1^T. W is out x in row-major, i.e. column-major
// in x out, so it enters transposed; the bias is a rank-1 GEMM with ones.
void Cnn::LinearForward(int tensor, const float* d_x, int n, float* d_y) {
  const ParamTensor& w = ParamTensors()[tensor];
  const int in = w.fan_in;
  const int out = static_cast<int>(w.count) / in;
  const float* d_w = params_.Get() + w.offset;
  const float* d_b = params_.Get() + ParamTensors()[tensor + 1].offset;
  Gemm(CUBLAS_OP_T, CUBLAS_OP_N, out, n, in, d_w, d_x, d_y, 0.0f);
  Gemm(CUBLAS_OP_N, CUBLAS_OP_N, out, n, 1, d_b, ones_.Get(), d_y, 1.0f);
}

// dW (in x out) = x dy^T, db = dy 1, dx (in x n) = W dy.
void Cnn::LinearBackward(int tensor, const float* d_x, const float* d_dy, int n,
                         float* d_dx) {
  const ParamTensor& w = ParamTensors()[tensor];
  const int in = w.fan_in;
  const int out = static_cast<int>(w.count) / in;
  float* d_dw = grads_.Get() + w.offset;
  float* d_db = grads_.Get() + ParamTensors()[tensor + 1].offset;
  Gemm(CUBLAS_OP_N, CUBLAS_OP_T, in, out, n, d_x, d_dy, d_dw, 0.0f);
  const float one = 1.0f;
  const float zero = 0.0f;
  CUBLAS_CHECK(cublasSgemv(cublas_, CUBLAS_OP_N, out, n, &one, d_dy, out,
                           ones_.Get(), 1, &zero, d_db, 1));
  Gemm(CUBLAS_OP_N, CUBLAS_OP_N, in, n, out, params_.Get() + w.offset, d_dy,
       d_dx, 0.0f);
}

void Cnn::Relu(cudnnTensorDescriptor_t desc, const float* d_x, float* d_y) {
  const float one = 1.0f;
  const float zero = 0.0f;
  CUDNN_CHECK(cudnnActivationForward(cudnn_, relu_desc_, &one, desc, d_x, &zero,
                                     desc, d_y));
}

// In place, with the ReLU output standing in for its input (same sign).
void Cnn::ReluBackward(cudnnTensorDescriptor_t desc, const float* d_y,
                       float* d_dy) {
  const float one = 1.0f;
  const float zero = 0.0f;
  CUDNN_CHECK(cudnnActivationBackward(cudnn_, relu_desc_, &one, desc, d_y, desc,
                                      d_dy, desc, d_y, &zero, desc, d_dy));
}

// ---------------------------------------------------------------------------
// Cnn: training step
// ---------------------------------------------------------------------------

void Cnn::Forward(const float* d_x, int n) {
  SetRows(n);
  const float* d_in = d_x;
  for (int k = 0; k < conv_count; ++k) {
    const ParamTensor& w = ParamTensors()[2 * k];
    float* d_p = conv_p_[k] ? conv_p_[k]->Get() : nullptr;
    convs_[k]->Forward(d_in, params_.Get() + w.offset,
                       params_.Get() + w.offset + w.count, conv_y_[k]->Get(),
                       d_p, workspace_->Get());
    d_in = d_p != nullptr ? d_p : conv_y_[k]->Get();
  }
  LinearForward(fc1_weight, d_in, n, fc1_.Get());
  LayerNormForward(fc1_.Get(), params_.Get() + ParamTensors()[ln_gamma].offset,
                   params_.Get() + ParamTensors()[ln_beta].offset, n,
                   fc1_features, norm_.Get(), mean_.Get(), rstd_.Get(),
                   stream_);
  Relu(fc1_desc_, norm_.Get(), relu1_.Get());
  LinearForward(fc2_weight, relu1_.Get(), n, fc2_.Get());
  Relu(fc2_desc_, fc2_.Get(), fc2_.Get());
  LinearForward(fc3_weight, fc2_.Get(), n, logits_.Get());
}

void Cnn::Loss(const int* d_labels, int n, float* d_loss, float* d_correct) {
  SoftmaxCrossEntropy(logits_.Get(), d_labels, n, class_count, probs_.Get(),
                      row_loss_.Get(), pred_.Get(), correct_.Get(), stream_);
  ReduceSum(row_loss_.Get(), n, 1.0f / static_cast<float>(n), partial_.Get(),
            d_loss, stream_);
  ReduceSum(correct_.Get(), n, 1.0f, partial_.Get(), d_correct, stream_);
}

// Walks the conv blocks from the last one. d_grad holds the gradient of the
// conv5 output; conv1 skips its input gradient.
void Cnn::ConvBackward(const float* d_x, float* d_grad, float* d_scratch) {
  for (int k = conv_count - 1; k >= 0; --k) {
    const ParamTensor& w = ParamTensors()[2 * k];
    const float* d_in = d_x;
    if (k > 0) {
      d_in = conv_p_[k - 1] ? conv_p_[k - 1]->Get() : conv_y_[k - 1]->Get();
    }
    const float* d_p = conv_p_[k] ? conv_p_[k]->Get() : nullptr;
    float* d_dx = convs_[k]->Backward(
        d_in, params_.Get() + w.offset, conv_y_[k]->Get(), d_p, d_grad,
        d_scratch, grads_.Get() + w.offset, grads_.Get() + w.offset + w.count,
        k > 0, workspace_->Get());
    if (d_dx != nullptr) {
      d_scratch = d_dx == d_grad ? d_scratch : d_grad;
      d_grad = d_dx;
    }
  }
}

void Cnn::Backward(const float* d_x, const int* d_labels, int n) {
  float* d_a = grad_a_.Get();
  float* d_b = grad_b_.Get();
  SoftmaxCrossEntropyBackward(probs_.Get(), d_labels, n, class_count, d_a,
                              stream_);
  LinearBackward(fc3_weight, fc2_.Get(), d_a, n, d_b);
  ReluBackward(fc2_desc_, fc2_.Get(), d_b);
  LinearBackward(fc2_weight, relu1_.Get(), d_b, n, d_a);
  ReluBackward(fc1_desc_, relu1_.Get(), d_a);
  float* d_grads = grads_.Get();
  LayerNormBackward(fc1_.Get(), params_.Get() + ParamTensors()[ln_gamma].offset,
                    mean_.Get(), rstd_.Get(), d_a, n, fc1_features, d_b,
                    d_grads + ParamTensors()[ln_gamma].offset,
                    d_grads + ParamTensors()[ln_beta].offset, stream_);
  LinearBackward(fc1_weight, Flat(), d_b, n, d_a);
  ConvBackward(d_x, d_a, d_b);
}

void Cnn::Update(const float* d_lr, const SgdConfig& sgd) {
  const int n = static_cast<int>(ParamCount());
  SgdMomentumKernel<<<(n + map_block - 1) / map_block, map_block, 0, stream_>>>(
      params_.Get(), grads_.Get(), velocity_.Get(), n, d_lr, sgd.momentum,
      sgd.weight_decay);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace lab5
