#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "config/alexnet.h"
#include "config/cifar100_constants.h"
#include "config/kernels.h"
#include "cuda_event.h"
#include "cuda_utils.h"
#include "kernels/kernels.h"
#include "model/alexnet.h"

namespace lab5 {
namespace {

constexpr float one_constant = 1.0f;
constexpr float zero_constant = 0.0f;

void CheckCudnn(cudnnStatus_t status, const char *operation) {
  if (status != CUDNN_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudnnGetErrorString(status));
  }
}

void CheckCublas(cublasStatus_t status, const char *operation) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(operation) + ": cuBLAS status " +
                             std::to_string(status));
  }
}

__global__ void AddBiasRelu(const float *input, const float *bias,
                            std::size_t count, int channels, int spatial,
                            bool relu, float *output) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i < count) {
    const float value = input[i] + bias[(i / spatial) % channels];
    output[i] = relu ? fmaxf(value, 0.0f) : value;
  }
}

__global__ void ReluForward(float *values, std::size_t count) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i < count) {
    values[i] = fmaxf(values[i], 0.0f);
  }
}

__global__ void ReluBackward(const float *activation, float *gradient,
                             std::size_t count) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i < count && activation[i] <= 0.0f) {
    gradient[i] = 0.0f;
  }
}

__global__ void LinearBiasBackward(const float *gradient, int batch, int width,
                                   float *bias_gradient) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col < width) {
    float sum = 0.0f;
    for (int row = 0; row < batch; ++row) {
      sum += gradient[static_cast<std::size_t>(row) * width + col];
    }
    bias_gradient[col] = sum;
  }
}

__global__ void SgdUpdate(float *values, const float *gradients,
                          float *velocity, std::size_t count, float rate,
                          float momentum, float weight_decay) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i < count) {
    float update = gradients[i] + weight_decay * values[i];
    if (velocity != nullptr) {
      update += momentum * velocity[i];
      velocity[i] = update;
    }
    values[i] -= rate * update;
  }
}

struct TensorShape {
  int channels;
  int height;
  int width;

  std::size_t Elements() const {
    return static_cast<std::size_t>(channels) * height * width;
  }
};

void SetTensor(cudnnTensorDescriptor_t desc, int batch, TensorShape shape) {
  CheckCudnn(cudnnSetTensor4dDescriptor(desc, CUDNN_TENSOR_NCHW,
                                        CUDNN_DATA_FLOAT, batch, shape.channels,
                                        shape.height, shape.width),
             "cudnnSetTensor4dDescriptor");
}

template <typename Descriptor, auto Destroy>
using CudnnDescriptor =
    std::unique_ptr<std::remove_pointer_t<Descriptor>, decltype(Destroy)>;

template <typename Owner, typename Descriptor>
void CreateDescriptor(Owner &owner, cudnnStatus_t (*create)(Descriptor *),
                      const char *operation) {
  Descriptor descriptor = nullptr;
  CheckCudnn(create(&descriptor), operation);
  owner.reset(descriptor);
}

struct ConvAlgorithm {
  cudnnConvolutionFwdAlgoPerf_t forward{};
  cudnnConvolutionBwdFilterAlgoPerf_t filter{};
  cudnnConvolutionBwdDataAlgoPerf_t data{};
};

template <typename Perf, std::size_t Capacity, typename Run>
Perf SelectAlgorithm(const std::array<Perf, Capacity> &results, int count,
                     bool tune, CudaStream stream,
                     cudnnConvolutionDescriptor_t desc, Run run) {
  if (tune) {
    CudaEvent start, stop;
    float fastest = std::numeric_limits<float>::max();
    int best = -1;
    for (int i = 0; i < count; ++i) {
      const auto &candidate = results[i];
      if (candidate.status != CUDNN_STATUS_SUCCESS ||
          candidate.memory > workspace_bytes_constant ||
          candidate.mathType == CUDNN_TENSOR_OP_MATH_ALLOW_CONVERSION) {
        continue;
      }
      CheckCudnn(cudnnSetConvolutionMathType(desc, candidate.mathType),
                 "set tuning math");
      const auto status = run(candidate);
      if (status == CUDNN_STATUS_NOT_SUPPORTED) {
        continue;
      }
      CheckCudnn(status, "warm up convolution");
      start.Record(stream);
      for (int trial = 0; trial < autotune_repeats_constant; ++trial) {
        CheckCudnn(run(candidate), "benchmark convolution");
      }
      stop.Record(stream);
      stop.Wait();
      const float elapsed = stop.MillisecondsSince(start);
      if (elapsed < fastest) {
        fastest = elapsed;
        best = i;
      }
    }
    CheckCudnn(cudnnSetConvolutionMathType(desc, CUDNN_FMA_MATH),
               "restore tuning math");
    if (best >= 0) {
      return results[best];
    }
    throw std::runtime_error(
        "No usable convolution algorithm during autotuning");
  }
  for (int i = 0; i < count; ++i) {
    if (results[i].status == CUDNN_STATUS_SUCCESS &&
        results[i].memory <= workspace_bytes_constant) {
      return results[i];
    }
  }
  throw std::runtime_error("No cuDNN convolution algorithm fits the workspace");
}

struct ConvStage {
  ConvSpec spec{};
  TensorShape input_shape{};
  TensorShape conv_shape{};
  TensorShape output_shape{};
  std::size_t weights_index{};
  std::size_t bias_index{};

  CudnnDescriptor<cudnnTensorDescriptor_t, cudnnDestroyTensorDescriptor>
      input_desc{nullptr, cudnnDestroyTensorDescriptor},
      conv_desc{nullptr, cudnnDestroyTensorDescriptor},
      bias_desc{nullptr, cudnnDestroyTensorDescriptor},
      pool_output_desc{nullptr, cudnnDestroyTensorDescriptor};
  CudnnDescriptor<cudnnFilterDescriptor_t, cudnnDestroyFilterDescriptor>
      filter_desc{nullptr, cudnnDestroyFilterDescriptor};
  CudnnDescriptor<cudnnConvolutionDescriptor_t,
                  cudnnDestroyConvolutionDescriptor>
      convolution_desc{nullptr, cudnnDestroyConvolutionDescriptor};
  CudnnDescriptor<cudnnPoolingDescriptor_t, cudnnDestroyPoolingDescriptor>
      pool_desc{nullptr, cudnnDestroyPoolingDescriptor};

  ConvAlgorithm algorithms;
  const float *input = nullptr;

  DeviceBuffer<float> relu_output{nullptr, cudaFree};
  DeviceBuffer<float> pool_output{nullptr, cudaFree};

  const float *Output() const {
    return spec.max_pool ? pool_output.get() : relu_output.get();
  }

  void Initialize(int max_batch) {
    CreateDescriptor(input_desc, cudnnCreateTensorDescriptor, "create input");
    CreateDescriptor(conv_desc, cudnnCreateTensorDescriptor,
                     "create conv output");
    CreateDescriptor(bias_desc, cudnnCreateTensorDescriptor,
                     "create conv bias");
    CreateDescriptor(filter_desc, cudnnCreateFilterDescriptor, "create filter");
    CreateDescriptor(convolution_desc, cudnnCreateConvolutionDescriptor,
                     "create convolution");

    const int kernel = spec.kernel_size;
    CheckCudnn(cudnnSetFilter4dDescriptor(
                   filter_desc.get(), CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW,
                   spec.output_channels, input_shape.channels, kernel, kernel),
               "cudnnSetFilter4dDescriptor");
    CheckCudnn(cudnnSetConvolution2dDescriptor(
                   convolution_desc.get(), spec.padding, spec.padding, 1, 1, 1,
                   1, CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT),
               "cudnnSetConvolution2dDescriptor");
    SetTensor(bias_desc.get(), 1, {spec.output_channels, 1, 1});
    relu_output = AllocateDevice<float>(max_batch * conv_shape.Elements());

    if (spec.max_pool) {
      CreateDescriptor(pool_desc, cudnnCreatePoolingDescriptor, "create pool");
      CreateDescriptor(pool_output_desc, cudnnCreateTensorDescriptor,
                       "create pool output");
      CheckCudnn(cudnnSetPooling2dDescriptor(
                     pool_desc.get(), CUDNN_POOLING_MAX, CUDNN_PROPAGATE_NAN,
                     pool_size_constant, pool_size_constant, 0, 0,
                     pool_size_constant, pool_size_constant),
                 "cudnnSetPooling2dDescriptor");
      pool_output = AllocateDevice<float>(max_batch * output_shape.Elements());
    }
  }

  void SetBatch(int batch) {
    SetTensor(input_desc.get(), batch, input_shape);
    SetTensor(conv_desc.get(), batch, conv_shape);
    if (spec.max_pool) {
      SetTensor(pool_output_desc.get(), batch, output_shape);
    }
  }

  cudnnConvolutionBwdDataAlgoPerf_t FindDataAlgorithm(
      cudnnHandle_t handle, bool tune, CudaStream stream, void *workspace,
      float *x, const float *dy, const float *weights) {
    std::array<cudnnConvolutionBwdDataAlgoPerf_t,
               CUDNN_CONVOLUTION_BWD_DATA_ALGO_COUNT>
        data;
    int count = 0;
    CheckCudnn(
        cudnnGetConvolutionBackwardDataAlgorithm_v7(
            handle, filter_desc.get(), conv_desc.get(), convolution_desc.get(),
            input_desc.get(), data.size(), &count, data.data()),
        "cudnnGetConvolutionBackwardDataAlgorithm_v7");
    return SelectAlgorithm(
        data, count, tune, stream, convolution_desc.get(),
        [&](const auto &algo) {
          return cudnnConvolutionBackwardData(
              handle, &one_constant, filter_desc.get(), weights,
              conv_desc.get(), dy, convolution_desc.get(), algo.algo, workspace,
              algo.memory, &zero_constant, input_desc.get(), x);
        });
  }

  ConvAlgorithm FindAlgorithms(cudnnHandle_t handle, bool need_input_gradient,
                               bool tune, CudaStream stream, void *workspace,
                               float *x, float *dy, const float *weights,
                               float *dw) {
    std::array<cudnnConvolutionFwdAlgoPerf_t, CUDNN_CONVOLUTION_FWD_ALGO_COUNT>
        forward;
    std::array<cudnnConvolutionBwdFilterAlgoPerf_t,
               CUDNN_CONVOLUTION_BWD_FILTER_ALGO_COUNT>
        filter;
    int count = 0;
    ConvAlgorithm result;
    CheckCudnn(
        cudnnSetConvolutionMathType(convolution_desc.get(), CUDNN_FMA_MATH),
        "cudnnSetConvolutionMathType");
    CheckCudnn(
        cudnnGetConvolutionForwardAlgorithm_v7(
            handle, input_desc.get(), filter_desc.get(), convolution_desc.get(),
            conv_desc.get(), forward.size(), &count, forward.data()),
        "cudnnGetConvolutionForwardAlgorithm_v7");
    result.forward = SelectAlgorithm(
        forward, count, tune, stream, convolution_desc.get(),
        [&](const auto &algo) {
          return cudnnConvolutionForward(
              handle, &one_constant, input_desc.get(), x, filter_desc.get(),
              weights, convolution_desc.get(), algo.algo, workspace,
              algo.memory, &zero_constant, conv_desc.get(), dy);
        });

    CheckCudnn(
        cudnnGetConvolutionBackwardFilterAlgorithm_v7(
            handle, input_desc.get(), conv_desc.get(), convolution_desc.get(),
            filter_desc.get(), filter.size(), &count, filter.data()),
        "cudnnGetConvolutionBackwardFilterAlgorithm_v7");
    result.filter = SelectAlgorithm(
        filter, count, tune, stream, convolution_desc.get(),
        [&](const auto &algo) {
          return cudnnConvolutionBackwardFilter(
              handle, &one_constant, input_desc.get(), x, conv_desc.get(), dy,
              convolution_desc.get(), algo.algo, workspace, algo.memory,
              &zero_constant, filter_desc.get(), dw);
        });

    if (need_input_gradient) {
      result.data =
          FindDataAlgorithm(handle, tune, stream, workspace, x, dy, weights);
    }
    return result;
  }
};

struct LinearStage {
  int input_features;
  int output_features;
  std::size_t weights_index = 0;
  std::size_t bias_index = 0;
  const float *input = nullptr;
  DeviceBuffer<float> output{nullptr, cudaFree};
};

std::array<ConvStage, conv_specs_constant.size()> MakeConvStages() {
  std::array<ConvStage, conv_specs_constant.size()> stages{};
  TensorShape input{image_channels_constant, image_size_constant,
                    image_size_constant};
  for (std::size_t i = 0; i < stages.size(); ++i) {
    auto &stage = stages[i];
    stage.spec = conv_specs_constant[i];
    stage.input_shape = input;
    stage.conv_shape = {
        stage.spec.output_channels,
        input.height + 2 * stage.spec.padding - stage.spec.kernel_size + 1,
        input.width + 2 * stage.spec.padding - stage.spec.kernel_size + 1,
    };
    stage.output_shape = stage.conv_shape;
    if (stage.spec.max_pool) {
      stage.output_shape.height /= pool_size_constant;
      stage.output_shape.width /= pool_size_constant;
    }
    stage.weights_index = 2 * i;
    stage.bias_index = 2 * i + 1;
    input = stage.output_shape;
  }
  return stages;
}

}  // namespace

struct AlexNet::Impl {
  struct ParameterBuffer {
    DeviceBuffer<float> values;
    DeviceBuffer<float> gradients;
    DeviceBuffer<float> velocity;
    std::size_t count;
  };

  struct ActivationView {
    std::string name;
    std::vector<std::size_t> shape;
    const float *data;
  };

  Impl(std::size_t capacity, std::uint32_t seed, CudaStream stream,
       float momentum, float weight_decay, bool tune)
      : stream(stream),
        momentum(momentum),
        weight_decay(weight_decay),
        autotune(tune) {
    if (!(momentum >= 0.0f && momentum < 1.0f) ||
        !std::isfinite(weight_decay) || weight_decay < 0.0f) {
      throw std::invalid_argument("Invalid SGD parameters");
    }
    const auto max_elements = MaxActivationElements();
    if (capacity == 0 ||
        capacity > std::numeric_limits<int>::max() / max_elements) {
      throw std::invalid_argument("Invalid AlexNet batch capacity");
    }
    max_batch = static_cast<int>(capacity);

    InitializeHandles();

    std::mt19937 rng(seed);
    for (auto &stage : conv_stages) {
      stage.Initialize(max_batch);
      const auto fan_in = stage.input_shape.channels * stage.spec.kernel_size *
                          stage.spec.kernel_size;
      AddWeights(fan_in, stage.spec.output_channels, rng);
      AddParameter(std::vector<float>(stage.spec.output_channels, 0.0f));
    }

    linear_stages[0].input_features =
        static_cast<int>(conv_stages.back().output_shape.Elements());
    for (auto &stage : linear_stages) {
      stage.weights_index = parameters.size();
      AddWeights(stage.input_features, stage.output_features, rng);
      stage.bias_index = parameters.size();
      AddParameter(std::vector<float>(stage.output_features, 0.0f));
      stage.output = AllocateDevice<float>(capacity * stage.output_features);
    }

    gamma_index = parameters.size();
    AddParameter(std::vector<float>(linear_stages[0].output_features, 1.0f));
    norm_beta_index = parameters.size();
    AddParameter(std::vector<float>(linear_stages[0].output_features, 0.0f));
    norm_output =
        AllocateDevice<float>(capacity * linear_stages[0].output_features);
    norm_mean = AllocateDevice<float>(capacity);
    norm_inv_std = AllocateDevice<float>(capacity);

    grad_a = AllocateDevice<float>(capacity * max_elements);
    grad_b = AllocateDevice<float>(capacity * max_elements);
    workspace = AllocateDevice<unsigned char>(workspace_bytes_constant);
    SetBatch(max_batch);
  }

  void InitializeHandles() {
    CreateDescriptor(cudnn, cudnnCreate, "cudnnCreate");
    CheckCudnn(cudnnSetStream(cudnn.get(), stream), "cudnnSetStream");
    cublasHandle_t handle = nullptr;
    CheckCublas(cublasCreate(&handle), "cublasCreate");
    cublas.reset(handle);
    CheckCublas(cublasSetStream(cublas.get(), stream), "cublasSetStream");
  }

  std::size_t MaxActivationElements() const {
    std::size_t max_elements = image_elements_constant;
    for (const auto &stage : conv_stages) {
      max_elements = std::max(max_elements, stage.conv_shape.Elements());
    }
    for (const auto &stage : linear_stages) {
      max_elements = std::max(max_elements,
                              static_cast<std::size_t>(stage.output_features));
    }
    return max_elements;
  }

  void AddParameter(const std::vector<float> &initial) {
    auto values = AllocateDevice<float>(initial.size());
    auto gradients = AllocateDevice<float>(initial.size());
    auto velocity = AllocateDevice<float>(momentum > 0.0f ? initial.size() : 0);
    if (velocity) {
      CheckCuda(cudaMemsetAsync(velocity.get(), 0,
                                initial.size() * sizeof(float), stream),
                "initialize SGD velocity");
    }
    CopyCuda(values.get(), initial.data(), initial.size(),
             cudaMemcpyHostToDevice, stream);
    CheckCuda(cudaMemsetAsync(gradients.get(), 0,
                              initial.size() * sizeof(float), stream),
              "initialize parameter gradients");
    CheckCuda(cudaStreamSynchronize(stream), "initialize model parameter");
    parameters.push_back({std::move(values), std::move(gradients),
                          std::move(velocity), initial.size()});
  }

  void AddWeights(int fan_in, int fan_out, std::mt19937 &rng) {
    std::normal_distribution<float> distribution(
        0.0f, std::sqrt(2.0f / static_cast<float>(fan_in)));
    std::vector<float> values(static_cast<std::size_t>(fan_in) * fan_out);
    for (float &value : values) {
      value = distribution(rng);
    }
    AddParameter(values);
  }

  void SetBatch(int batch) {
    if (batch == descriptor_batch) {
      return;
    }
    for (auto &stage : conv_stages) {
      stage.SetBatch(batch);
    }

    auto found = convolution_algorithms.find(batch);
    if (found == convolution_algorithms.end()) {
      std::array<ConvAlgorithm, conv_specs_constant.size()> plans;
      for (std::size_t i = 0; i < conv_stages.size(); ++i) {
        auto &stage = conv_stages[i];
        auto &weights = parameters[stage.weights_index];
        if (autotune) {
          CheckCuda(
              cudaMemsetAsync(
                  grad_a.get(), 0,
                  batch * stage.input_shape.Elements() * sizeof(float), stream),
              "initialize autotune input");
        }
        plans[i] =
            stage.FindAlgorithms(cudnn.get(), i != 0, autotune, stream,
                                 workspace.get(), grad_a.get(), grad_b.get(),
                                 weights.values.get(), weights.gradients.get());
      }
      found = convolution_algorithms.emplace(batch, plans).first;
    }
    for (std::size_t i = 0; i < conv_stages.size(); ++i) {
      conv_stages[i].algorithms = found->second[i];
    }
    descriptor_batch = batch;
  }

  void ConvForward(ConvStage &stage, const float *input, int batch) {
    stage.input = input;
    const auto &algorithm = stage.algorithms.forward;
    CheckCudnn(cudnnSetConvolutionMathType(stage.convolution_desc.get(),
                                           algorithm.mathType),
               "set forward convolution math type");
    CheckCudnn(cudnnConvolutionForward(
                   cudnn.get(), &one_constant, stage.input_desc.get(), input,
                   stage.filter_desc.get(),
                   parameters[stage.weights_index].values.get(),
                   stage.convolution_desc.get(), algorithm.algo,
                   workspace.get(), algorithm.memory, &zero_constant,
                   stage.conv_desc.get(), stage.relu_output.get()),
               "cudnnConvolutionForward");

    const auto count = batch * stage.conv_shape.Elements();
    AddBiasRelu<<<BlocksFor(count, model_threads_constant),
                  model_threads_constant, 0, stream>>>(
        stage.relu_output.get(), parameters[stage.bias_index].values.get(),
        count, stage.conv_shape.channels,
        stage.conv_shape.height * stage.conv_shape.width, true,
        stage.relu_output.get());
    CheckCuda(cudaGetLastError(), "conv bias and ReLU");
    if (stage.spec.max_pool) {
      CheckCudnn(
          cudnnPoolingForward(cudnn.get(), stage.pool_desc.get(), &one_constant,
                              stage.conv_desc.get(), stage.relu_output.get(),
                              &zero_constant, stage.pool_output_desc.get(),
                              stage.pool_output.get()),
          "cudnnPoolingForward");
    }
  }

  void LinearForward(LinearStage &stage, const float *input, int batch,
                     bool relu) {
    stage.input = input;
    const int in = stage.input_features;
    const int out = stage.output_features;
    CheckCublas(
        cublasSgemm(cublas.get(), CUBLAS_OP_T, CUBLAS_OP_N, out, batch, in,
                    &one_constant, parameters[stage.weights_index].values.get(),
                    in, input, in, &zero_constant, stage.output.get(), out),
        "linear forward GEMM");
    const auto count = static_cast<std::size_t>(batch) * out;
    AddBiasRelu<<<BlocksFor(count, model_threads_constant),
                  model_threads_constant, 0, stream>>>(
        stage.output.get(), parameters[stage.bias_index].values.get(), count,
        out, 1, relu, stage.output.get());
    CheckCuda(cudaGetLastError(), "linear bias and activation");
  }

  void LinearBackward(const LinearStage &stage, const float *gradient,
                      float *input_gradient, int batch) {
    const int in = stage.input_features;
    const int out = stage.output_features;
    auto &weights = parameters[stage.weights_index];
    CheckCublas(cublasSgemm(cublas.get(), CUBLAS_OP_N, CUBLAS_OP_T, in, out,
                            batch, &one_constant, stage.input, in, gradient,
                            out, &zero_constant, weights.gradients.get(), in),
                "linear weight gradient GEMM");
    CheckCublas(cublasSgemm(cublas.get(), CUBLAS_OP_N, CUBLAS_OP_N, in, batch,
                            out, &one_constant, weights.values.get(), in,
                            gradient, out, &zero_constant, input_gradient, in),
                "linear input gradient GEMM");
    LinearBiasBackward<<<BlocksFor(out, model_threads_constant),
                         model_threads_constant, 0, stream>>>(
        gradient, batch, out, parameters[stage.bias_index].gradients.get());
    CheckCuda(cudaGetLastError(), "linear bias gradient");
  }

  void ConvBackward(const ConvStage &stage, float *&gradient, float *&scratch,
                    int batch, bool need_input_gradient) {
    if (stage.spec.max_pool) {
      CheckCudnn(cudnnPoolingBackward(
                     cudnn.get(), stage.pool_desc.get(), &one_constant,
                     stage.pool_output_desc.get(), stage.pool_output.get(),
                     stage.pool_output_desc.get(), gradient,
                     stage.conv_desc.get(), stage.relu_output.get(),
                     &zero_constant, stage.conv_desc.get(), scratch),
                 "cudnnPoolingBackward");
      std::swap(gradient, scratch);
    }

    const auto count = batch * stage.conv_shape.Elements();
    ReluBackward<<<BlocksFor(count, model_threads_constant),
                   model_threads_constant, 0, stream>>>(stage.relu_output.get(),
                                                        gradient, count);
    CheckCuda(cudaGetLastError(), "conv ReLU gradient");
    CheckCudnn(cudnnConvolutionBackwardBias(
                   cudnn.get(), &one_constant, stage.conv_desc.get(), gradient,
                   &zero_constant, stage.bias_desc.get(),
                   parameters[stage.bias_index].gradients.get()),
               "cudnnConvolutionBackwardBias");

    auto &weights = parameters[stage.weights_index];
    const auto &filter_algo = stage.algorithms.filter;
    CheckCudnn(cudnnSetConvolutionMathType(stage.convolution_desc.get(),
                                           filter_algo.mathType),
               "set filter gradient math type");
    CheckCudnn(
        cudnnConvolutionBackwardFilter(
            cudnn.get(), &one_constant, stage.input_desc.get(), stage.input,
            stage.conv_desc.get(), gradient, stage.convolution_desc.get(),
            filter_algo.algo, workspace.get(), filter_algo.memory,
            &zero_constant, stage.filter_desc.get(), weights.gradients.get()),
        "cudnnConvolutionBackwardFilter");
    if (need_input_gradient) {
      const auto &data_algo = stage.algorithms.data;
      CheckCudnn(cudnnSetConvolutionMathType(stage.convolution_desc.get(),
                                             data_algo.mathType),
                 "set input gradient math type");
      CheckCudnn(cudnnConvolutionBackwardData(
                     cudnn.get(), &one_constant, stage.filter_desc.get(),
                     weights.values.get(), stage.conv_desc.get(), gradient,
                     stage.convolution_desc.get(), data_algo.algo,
                     workspace.get(), data_algo.memory, &zero_constant,
                     stage.input_desc.get(), scratch),
                 "cudnnConvolutionBackwardData");
      std::swap(gradient, scratch);
    }
  }

  std::size_t ParameterCount() const {
    std::size_t count = 0;
    for (const auto &buffer : parameters) {
      count += buffer.count;
    }
    return count;
  }

  std::vector<float> DownloadParameters(
      DeviceBuffer<float> ParameterBuffer::*field) const {
    std::vector<float> result(ParameterCount());
    std::size_t offset = 0;
    for (const auto &buffer : parameters) {
      if (buffer.count != 0) {
        CopyCuda(result.data() + offset, (buffer.*field).get(), buffer.count,
                 cudaMemcpyDeviceToHost, stream);
        offset += buffer.count;
      }
    }
    CheckCuda(cudaStreamSynchronize(stream), "download model parameters");
    return result;
  }

  CudaStream stream;
  float momentum;
  float weight_decay;
  bool autotune;
  CudnnDescriptor<cudnnHandle_t, cudnnDestroy> cudnn{nullptr, cudnnDestroy};
  std::unique_ptr<std::remove_pointer_t<cublasHandle_t>,
                  decltype(&cublasDestroy)>
      cublas{nullptr, cublasDestroy};
  int max_batch = 0;
  int descriptor_batch = 0;
  int last_batch = 0;
  bool has_gradients = false;
  std::array<ConvStage, conv_specs_constant.size()> conv_stages =
      MakeConvStages();
  std::array<LinearStage, 3> linear_stages{
      {{0, hidden1_constant},
       {hidden1_constant, hidden2_constant},
       {hidden2_constant, class_count_constant}}};
  std::map<int, std::array<ConvAlgorithm, conv_specs_constant.size()>>
      convolution_algorithms;
  std::size_t gamma_index = 0;
  std::size_t norm_beta_index = 0;
  DeviceBuffer<float> norm_output{nullptr, cudaFree};
  DeviceBuffer<float> norm_mean{nullptr, cudaFree};
  DeviceBuffer<float> norm_inv_std{nullptr, cudaFree};
  DeviceBuffer<float> grad_a{nullptr, cudaFree};
  DeviceBuffer<float> grad_b{nullptr, cudaFree};
  DeviceBuffer<unsigned char> workspace{nullptr, cudaFree};
  std::vector<ParameterBuffer> parameters;
  std::vector<ActivationView> activations;
};

AlexNet::AlexNet(std::size_t max_batch_size, std::uint32_t seed,
                 CudaStream stream, float momentum, float weight_decay,
                 bool autotune)
    : impl_(std::make_unique<Impl>(max_batch_size, seed, stream, momentum,
                                   weight_decay, autotune)) {}

AlexNet::~AlexNet() = default;

const float *AlexNet::Forward(const float *images, std::size_t batch_size) {
  auto &model = *impl_;
  if (images == nullptr || batch_size == 0 ||
      batch_size > static_cast<std::size_t>(model.max_batch)) {
    throw std::invalid_argument("Invalid AlexNet input or batch size");
  }

  const auto batch = static_cast<int>(batch_size);
  model.last_batch = 0;
  model.has_gradients = false;
  model.SetBatch(batch);
  model.activations.clear();

  const float *input = images;
  for (std::size_t i = 0; i < model.conv_stages.size(); ++i) {
    auto &stage = model.conv_stages[i];
    model.ConvForward(stage, input, batch);
    input = stage.Output();
    const auto shape = stage.output_shape;
    model.activations.push_back(
        {"stage" + std::to_string(i + 1),
         {batch_size, static_cast<std::size_t>(shape.channels),
          static_cast<std::size_t>(shape.height),
          static_cast<std::size_t>(shape.width)},
         input});
  }

  auto &fc1 = model.linear_stages[0];
  auto &fc2 = model.linear_stages[1];
  auto &fc3 = model.linear_stages[2];
  model.LinearForward(fc1, input, batch, false);
  LayerNormForward(
      fc1.output.get(), model.parameters[model.gamma_index].values.get(),
      model.parameters[model.norm_beta_index].values.get(), batch_size,
      fc1.output_features, norm_epsilon_constant, model.norm_output.get(),
      model.norm_mean.get(), model.norm_inv_std.get(), model.stream);
  CheckCuda(cudaGetLastError(), "LayerNorm forward");
  const auto norm_count = batch_size * fc1.output_features;
  ReluForward<<<BlocksFor(norm_count, model_threads_constant),
                model_threads_constant, 0, model.stream>>>(
      model.norm_output.get(), norm_count);
  CheckCuda(cudaGetLastError(), "LayerNorm ReLU");

  model.LinearForward(fc2, model.norm_output.get(), batch, true);
  model.LinearForward(fc3, fc2.output.get(), batch, false);
  model.activations.push_back(
      {"hidden1",
       {batch_size, static_cast<std::size_t>(fc1.output_features)},
       model.norm_output.get()});
  model.activations.push_back(
      {"hidden2",
       {batch_size, static_cast<std::size_t>(fc2.output_features)},
       fc2.output.get()});
  model.last_batch = batch;
  return fc3.output.get();
}

void AlexNet::Backward(const float *logit_gradients) {
  auto &model = *impl_;
  if (model.last_batch == 0 || logit_gradients == nullptr) {
    throw std::logic_error(
        "AlexNet backward requires a forward pass and logits gradients");
  }

  const int batch = model.last_batch;
  const auto &fc1 = model.linear_stages[0];
  const auto &fc2 = model.linear_stages[1];
  const auto &fc3 = model.linear_stages[2];
  float *gradient = model.grad_a.get();
  float *scratch = model.grad_b.get();

  model.LinearBackward(fc3, logit_gradients, gradient, batch);
  const auto fc2_count = static_cast<std::size_t>(batch) * fc2.output_features;
  ReluBackward<<<BlocksFor(fc2_count, model_threads_constant),
                 model_threads_constant, 0, model.stream>>>(
      fc2.output.get(), gradient, fc2_count);
  CheckCuda(cudaGetLastError(), "Linear 2 ReLU gradient");
  model.LinearBackward(fc2, gradient, scratch, batch);

  const auto fc1_count = static_cast<std::size_t>(batch) * fc1.output_features;
  ReluBackward<<<BlocksFor(fc1_count, model_threads_constant),
                 model_threads_constant, 0, model.stream>>>(
      model.norm_output.get(), scratch, fc1_count);
  CheckCuda(cudaGetLastError(), "LayerNorm ReLU gradient");
  auto &gamma = model.parameters[model.gamma_index];
  auto &norm_beta = model.parameters[model.norm_beta_index];
  LayerNormBackward(fc1.output.get(), gamma.values.get(), scratch,
                    model.norm_mean.get(), model.norm_inv_std.get(), batch,
                    fc1.output_features, gradient, gamma.gradients.get(),
                    norm_beta.gradients.get(), model.stream,
                    model.workspace.get(), workspace_bytes_constant);
  model.LinearBackward(fc1, gradient, scratch, batch);
  std::swap(gradient, scratch);

  for (std::size_t i = model.conv_stages.size(); i > 0; --i) {
    model.ConvBackward(model.conv_stages[i - 1], gradient, scratch, batch,
                       i > 1);
  }
  model.has_gradients = true;
}

void AlexNet::Step(float learning_rate) {
  auto &model = *impl_;
  if (!model.has_gradients) {
    throw std::logic_error("AlexNet step requires a backward pass");
  }
  for (auto &parameter : model.parameters) {
    SgdUpdate<<<BlocksFor(parameter.count, model_threads_constant),
                model_threads_constant, 0, model.stream>>>(
        parameter.values.get(), parameter.gradients.get(),
        parameter.velocity.get(), parameter.count, learning_rate,
        model.momentum, model.weight_decay);
    CheckCuda(cudaGetLastError(), "SGD parameter update");
  }
  model.last_batch = 0;
  model.has_gradients = false;
}

std::vector<float> AlexNet::GetParameters() const {
  return impl_->DownloadParameters(&Impl::ParameterBuffer::values);
}

void AlexNet::SetParameters(const std::vector<float> &parameters) {
  if (parameters.size() != impl_->ParameterCount()) {
    throw std::invalid_argument("AlexNet parameter count mismatch");
  }

  std::size_t offset = 0;
  for (auto &buffer : impl_->parameters) {
    if (buffer.count != 0) {
      CopyCuda(buffer.values.get(), parameters.data() + offset, buffer.count,
               cudaMemcpyHostToDevice, impl_->stream);
      if (buffer.velocity) {
        CheckCuda(cudaMemsetAsync(buffer.velocity.get(), 0,
                                  buffer.count * sizeof(float), impl_->stream),
                  "reset SGD velocity");
      }
      offset += buffer.count;
    }
  }
  CheckCuda(cudaStreamSynchronize(impl_->stream), "upload model parameters");
  impl_->last_batch = 0;
  impl_->has_gradients = false;
  impl_->activations.clear();
}

std::vector<float> AlexNet::GetGradients() const {
  return impl_->DownloadParameters(&Impl::ParameterBuffer::gradients);
}

std::vector<ActivationSnapshot> AlexNet::GetActivations() const {
  std::vector<ActivationSnapshot> result;
  result.reserve(impl_->activations.size());
  for (const auto &activation : impl_->activations) {
    std::size_t count = 1;
    for (const auto dim : activation.shape) {
      count *= dim;
    }
    result.push_back(
        {activation.name, activation.shape, std::vector<float>(count)});
  }

  for (std::size_t i = 0; i < result.size(); ++i) {
    if (!result[i].values.empty()) {
      CopyCuda(result[i].values.data(), impl_->activations[i].data,
               result[i].values.size(), cudaMemcpyDeviceToHost, impl_->stream);
    }
  }
  CheckCuda(cudaStreamSynchronize(impl_->stream), "download model activations");
  return result;
}

}  // namespace lab5
