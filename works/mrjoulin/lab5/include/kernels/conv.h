/**
 * @file conv.h
 * @brief One convolution block of the network on cuDNN: convolution, bias
 * and ReLU in one fused call, then an optional 2x2 max pool; and its
 * backward pass.
 */

#ifndef LAB5_KERNELS_CONV_H
#define LAB5_KERNELS_CONV_H

#include <cudnn.h>

#include <cstddef>
#include <string>

namespace lab5 {

/** Square convolution with stride 1 and "same" padding, then ReLU. */
struct ConvSpec {
  int in_channels;
  int out_channels;
  int kernel;
  int side;   // input height and width
  bool pool;  // 2x2 max pool with stride 2 after the ReLU

  int Pad() const { return kernel / 2; }
  int WeightCount() const {
    return out_channels * in_channels * kernel * kernel;
  }
  /** Floats of the activation after ReLU, per sample. */
  int ConvOutput() const { return out_channels * side * side; }
  /** Floats of the block output (after the pool, if any), per sample. */
  int Output() const { return pool ? ConvOutput() / 4 : ConvOutput(); }
};

/** How the cuDNN convolution algorithms are chosen. */
enum class ConvAlgo {
  Fixed,  // implicit GEMM forward, ALGO_1 backward: no workspace
  Auto    // cuDNN heuristics, deterministic, workspace up to a limit
};

const char* ConvAlgoName(ConvAlgo algo);

/** Upper bound for the workspace of one algorithm in ConvAlgo::Auto. */
constexpr std::size_t workspace_limit = std::size_t{64} << 20;

/**
 * Descriptors and algorithms of one block. Weights use the cuDNN/PyTorch
 * layout out x in x k x k; activations are NCHW.
 */
class ConvLayer {
 public:
  ConvLayer(cudnnHandle_t cudnn, const ConvSpec& spec, int capacity,
            ConvAlgo algo);
  ~ConvLayer();

  ConvLayer(const ConvLayer&) = delete;
  ConvLayer& operator=(const ConvLayer&) = delete;

  const ConvSpec& Spec() const { return spec_; }
  /** Chosen algorithms, "forward/backward data/backward filter". */
  std::string AlgorithmNames() const;
  /** Largest workspace any of the three convolution calls needs. */
  std::size_t WorkspaceBytes() const { return workspace_bytes_; }

  /** Sets the batch size of all descriptors (host only). */
  void SetRows(int n);

  /** d_y = ReLU(conv(d_x, d_w) + d_b), then d_p = maxpool(d_y) if pooled. */
  void Forward(const float* d_x, const float* d_w, const float* d_b, float* d_y,
               float* d_p, void* d_workspace) const;

  /**
   * d_grad holds the gradient of the block output (d_p if pooled, else d_y)
   * and is overwritten, as is d_scratch (ConvOutput floats per sample).
   * Writes dw and db. When need_dx is true, computes the input gradient and
   * returns the buffer that holds it (d_grad or d_scratch); otherwise returns
   * nullptr.
   */
  float* Backward(const float* d_x, const float* d_w, const float* d_y,
                  const float* d_p, float* d_grad, float* d_scratch,
                  float* d_dw, float* d_db, bool need_dx,
                  void* d_workspace) const;

 private:
  void ChooseAlgorithms(ConvAlgo algo);
  std::size_t QueryWorkspace() const;

  cudnnHandle_t cudnn_ = nullptr;
  ConvSpec spec_;
  int rows_ = 0;
  std::size_t workspace_bytes_ = 0;

  cudnnTensorDescriptor_t x_desc_ = nullptr;
  cudnnTensorDescriptor_t y_desc_ = nullptr;
  cudnnTensorDescriptor_t p_desc_ = nullptr;
  cudnnTensorDescriptor_t b_desc_ = nullptr;
  cudnnFilterDescriptor_t w_desc_ = nullptr;
  cudnnConvolutionDescriptor_t conv_desc_ = nullptr;
  cudnnActivationDescriptor_t relu_desc_ = nullptr;
  cudnnPoolingDescriptor_t pool_desc_ = nullptr;
  cudnnConvolutionFwdAlgo_t fwd_algo_{};
  cudnnConvolutionBwdDataAlgo_t bwd_data_algo_{};
  cudnnConvolutionBwdFilterAlgo_t bwd_filter_algo_{};
};

}  // namespace lab5

#endif  // LAB5_KERNELS_CONV_H
