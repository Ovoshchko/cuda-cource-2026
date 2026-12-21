/**
 * @file conv.cu
 * @brief Convolution block on cuDNN: descriptors, algorithm choice, fused
 * convolution + bias + ReLU, max pool, and the backward calls.
 */

#include "kernels/conv.h"

// Standard library and project headers.
#include <algorithm>
#include <string>

#include "utils/cuda_utils.h"
#include "utils/errors.h"

namespace lab5 {
namespace {

constexpr int pool_window = 2;
// Names of the cuDNN algorithm enums, in enum order.
const char* const fwd_names[] = {"implicit_gemm", "implicit_precomp_gemm",
                                 "gemm",          "direct",
                                 "fft",           "fft_tiling",
                                 "winograd",      "winograd_nonfused"};
const char* const data_names[] = {
    "algo0", "algo1", "fft", "fft_tiling", "winograd", "winograd_nonfused"};
const char* const filter_names[] = {
    "algo0",     "algo1", "fft", "algo3", "winograd", "winograd_nonfused",
    "fft_tiling"};

cudnnTensorDescriptor_t CreateTensor(int n, int c, int side) {
  cudnnTensorDescriptor_t desc = nullptr;
  CUDNN_CHECK(cudnnCreateTensorDescriptor(&desc));
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(desc, CUDNN_TENSOR_NCHW,
                                         CUDNN_DATA_FLOAT, n, c, side, side));
  return desc;
}

void SetTensor(cudnnTensorDescriptor_t desc, int n, int c, int side) {
  CUDNN_CHECK(cudnnSetTensor4dDescriptor(desc, CUDNN_TENSOR_NCHW,
                                         CUDNN_DATA_FLOAT, n, c, side, side));
}

// First algorithm of a heuristic list (fastest first) that is supported,
// deterministic and fits into the workspace limit.
template <typename Perf>
auto PickAlgorithm(const Perf* perf, int count, const char* what) {
  for (int i = 0; i < count; ++i) {
    if (perf[i].status == CUDNN_STATUS_SUCCESS &&
        perf[i].determinism == CUDNN_DETERMINISTIC &&
        perf[i].memory <= workspace_limit) {
      return perf[i].algo;
    }
  }
  throw RuntimeFailure(std::string("no deterministic cuDNN algorithm for ") +
                       what);
}

}  // namespace

const char* ConvAlgoName(ConvAlgo algo) {
  return algo == ConvAlgo::Fixed ? "fixed" : "auto";
}

ConvLayer::ConvLayer(cudnnHandle_t cudnn, const ConvSpec& spec, int capacity,
                     ConvAlgo algo)
    : cudnn_(cudnn), spec_(spec), rows_(capacity) {
  const int side = spec.side;
  x_desc_ = CreateTensor(capacity, spec.in_channels, side);
  y_desc_ = CreateTensor(capacity, spec.out_channels, side);
  p_desc_ = CreateTensor(capacity, spec.out_channels, side / pool_window);
  b_desc_ = CreateTensor(1, spec.out_channels, 1);
  CUDNN_CHECK(cudnnCreateFilterDescriptor(&w_desc_));
  CUDNN_CHECK(cudnnSetFilter4dDescriptor(
      w_desc_, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, spec.out_channels,
      spec.in_channels, spec.kernel, spec.kernel));
  CUDNN_CHECK(cudnnCreateConvolutionDescriptor(&conv_desc_));
  CUDNN_CHECK(cudnnSetConvolution2dDescriptor(
      conv_desc_, spec.Pad(), spec.Pad(), 1, 1, 1, 1, CUDNN_CROSS_CORRELATION,
      CUDNN_DATA_FLOAT));
  CUDNN_CHECK(cudnnCreateActivationDescriptor(&relu_desc_));
  CUDNN_CHECK(cudnnSetActivationDescriptor(relu_desc_, CUDNN_ACTIVATION_RELU,
                                           CUDNN_NOT_PROPAGATE_NAN, 0.0));
  CUDNN_CHECK(cudnnCreatePoolingDescriptor(&pool_desc_));
  CUDNN_CHECK(cudnnSetPooling2dDescriptor(
      pool_desc_, CUDNN_POOLING_MAX_DETERMINISTIC, CUDNN_NOT_PROPAGATE_NAN,
      pool_window, pool_window, 0, 0, pool_window, pool_window));
  ChooseAlgorithms(algo);
  workspace_bytes_ = QueryWorkspace();
}

ConvLayer::~ConvLayer() {
  cudnnDestroyPoolingDescriptor(pool_desc_);
  cudnnDestroyActivationDescriptor(relu_desc_);
  cudnnDestroyConvolutionDescriptor(conv_desc_);
  cudnnDestroyFilterDescriptor(w_desc_);
  cudnnDestroyTensorDescriptor(b_desc_);
  cudnnDestroyTensorDescriptor(p_desc_);
  cudnnDestroyTensorDescriptor(y_desc_);
  cudnnDestroyTensorDescriptor(x_desc_);
}

void ConvLayer::ChooseAlgorithms(ConvAlgo algo) {
  if (algo == ConvAlgo::Fixed) {
    fwd_algo_ = CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM;
    bwd_data_algo_ = CUDNN_CONVOLUTION_BWD_DATA_ALGO_1;
    bwd_filter_algo_ = CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1;
    return;
  }
  int count = 0;
  cudnnConvolutionFwdAlgoPerf_t fwd[CUDNN_CONVOLUTION_FWD_ALGO_COUNT];
  CUDNN_CHECK(cudnnGetConvolutionForwardAlgorithm_v7(
      cudnn_, x_desc_, w_desc_, conv_desc_, y_desc_,
      CUDNN_CONVOLUTION_FWD_ALGO_COUNT, &count, fwd));
  fwd_algo_ = PickAlgorithm(fwd, count, "forward");
  cudnnConvolutionBwdDataAlgoPerf_t data[CUDNN_CONVOLUTION_BWD_DATA_ALGO_COUNT];
  CUDNN_CHECK(cudnnGetConvolutionBackwardDataAlgorithm_v7(
      cudnn_, w_desc_, y_desc_, conv_desc_, x_desc_,
      CUDNN_CONVOLUTION_BWD_DATA_ALGO_COUNT, &count, data));
  bwd_data_algo_ = PickAlgorithm(data, count, "backward data");
  cudnnConvolutionBwdFilterAlgoPerf_t
      filter[CUDNN_CONVOLUTION_BWD_FILTER_ALGO_COUNT];
  CUDNN_CHECK(cudnnGetConvolutionBackwardFilterAlgorithm_v7(
      cudnn_, x_desc_, y_desc_, conv_desc_, w_desc_,
      CUDNN_CONVOLUTION_BWD_FILTER_ALGO_COUNT, &count, filter));
  bwd_filter_algo_ = PickAlgorithm(filter, count, "backward filter");
}

std::string ConvLayer::AlgorithmNames() const {
  return std::string(fwd_names[fwd_algo_]) + "/" + data_names[bwd_data_algo_] +
         "/" + filter_names[bwd_filter_algo_];
}

std::size_t ConvLayer::QueryWorkspace() const {
  std::size_t fwd = 0;
  std::size_t data = 0;
  std::size_t filter = 0;
  CUDNN_CHECK(cudnnGetConvolutionForwardWorkspaceSize(
      cudnn_, x_desc_, w_desc_, conv_desc_, y_desc_, fwd_algo_, &fwd));
  CUDNN_CHECK(cudnnGetConvolutionBackwardDataWorkspaceSize(
      cudnn_, w_desc_, y_desc_, conv_desc_, x_desc_, bwd_data_algo_, &data));
  CUDNN_CHECK(cudnnGetConvolutionBackwardFilterWorkspaceSize(
      cudnn_, x_desc_, y_desc_, conv_desc_, w_desc_, bwd_filter_algo_,
      &filter));
  return std::max({fwd, data, filter});
}

// The workspace was sized for the full batch; a smaller batch must not need
// more, which the check confirms.
void ConvLayer::SetRows(int n) {
  if (n == rows_) {
    return;
  }
  SetTensor(x_desc_, n, spec_.in_channels, spec_.side);
  SetTensor(y_desc_, n, spec_.out_channels, spec_.side);
  SetTensor(p_desc_, n, spec_.out_channels, spec_.side / pool_window);
  rows_ = n;
  if (QueryWorkspace() > workspace_bytes_) {
    throw RuntimeFailure("cuDNN workspace grew for a smaller batch");
  }
}

void ConvLayer::Forward(const float* d_x, const float* d_w, const float* d_b,
                        float* d_y, float* d_p, void* d_workspace) const {
  const float one = 1.0f;
  const float zero = 0.0f;
  // y = ReLU(1 * conv(x) + 0 * z + b), with z = y only as a placeholder.
  CUDNN_CHECK(cudnnConvolutionBiasActivationForward(
      cudnn_, &one, x_desc_, d_x, w_desc_, d_w, conv_desc_, fwd_algo_,
      d_workspace, workspace_bytes_, &zero, y_desc_, d_y, b_desc_, d_b,
      relu_desc_, y_desc_, d_y));
  if (spec_.pool) {
    CUDNN_CHECK(cudnnPoolingForward(cudnn_, pool_desc_, &one, y_desc_, d_y,
                                    &zero, p_desc_, d_p));
  }
}

float* ConvLayer::Backward(const float* d_x, const float* d_w, const float* d_y,
                           const float* d_p, float* d_grad, float* d_scratch,
                           float* d_dw, float* d_db, bool need_dx,
                           void* d_workspace) const {
  const float one = 1.0f;
  const float zero = 0.0f;
  float* d_dy = d_grad;
  float* d_free = d_scratch;
  if (spec_.pool) {
    CUDNN_CHECK(cudnnPoolingBackward(cudnn_, pool_desc_, &one, p_desc_, d_p,
                                     p_desc_, d_grad, y_desc_, d_y, &zero,
                                     y_desc_, d_scratch));
    std::swap(d_dy, d_free);
  }
  // ReLU backward in place. relu(z) > 0 exactly where z > 0, so the output y
  // stands in for the pre-activation, which the fused forward does not keep.
  CUDNN_CHECK(cudnnActivationBackward(cudnn_, relu_desc_, &one, y_desc_, d_y,
                                      y_desc_, d_dy, y_desc_, d_y, &zero,
                                      y_desc_, d_dy));
  CUDNN_CHECK(cudnnConvolutionBackwardBias(cudnn_, &one, y_desc_, d_dy, &zero,
                                           b_desc_, d_db));
  CUDNN_CHECK(cudnnConvolutionBackwardFilter(
      cudnn_, &one, x_desc_, d_x, y_desc_, d_dy, conv_desc_, bwd_filter_algo_,
      d_workspace, workspace_bytes_, &zero, w_desc_, d_dw));
  if (!need_dx) {
    return nullptr;
  }
  CUDNN_CHECK(cudnnConvolutionBackwardData(
      cudnn_, &one, w_desc_, d_w, y_desc_, d_dy, conv_desc_, bwd_data_algo_,
      d_workspace, workspace_bytes_, &zero, x_desc_, d_free));
  return d_free;
}

}  // namespace lab5
