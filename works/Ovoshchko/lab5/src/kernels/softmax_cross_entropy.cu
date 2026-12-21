#include <cuda_runtime_api.h>

#include "config/cifar100_constants.h"
#include "config/kernels.h"
#include "cuda_utils.h"
#include "kernels/kernels.h"

namespace lab5 {
namespace {

__global__ void SoftmaxForward(const float *logits, const int *labels,
                               std::size_t batch_size, float *probabilities,
                               float *__restrict__ mean_loss, int num_classes) {
  const std::size_t row =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  if (row >= batch_size) {
    return;
  }

  const float *row_logits = logits + row * num_classes;
  float *row_probs = probabilities + row * num_classes;

  float max_val = row_logits[0];

  for (int i = 1; i < num_classes; ++i) {
    max_val = fmaxf(max_val, row_logits[i]);
  }

  float sum_exp = 0.0f;
  for (int i = 0; i < num_classes; ++i) {
    const float e = expf(row_logits[i] - max_val);
    row_probs[i] = e;
    sum_exp += e;
  }

  const float inv_sum = 1.0f / sum_exp;
  for (int i = 0; i < num_classes; ++i) {
    row_probs[i] *= inv_sum;
  }

  const int target = labels[row];
  const float sample_loss = -(row_logits[target] - max_val - logf(sum_exp));
  atomicAdd(mean_loss, sample_loss / static_cast<float>(batch_size));
}

__global__ void SoftmaxCrossEntropyBackwardKernel(const float *probabilities,
                                                  const int *labels,
                                                  std::size_t batch_size,
                                                  float *logit_gradients) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t row = i / class_count_constant;
  if (row >= batch_size) {
    return;
  }

  const int column = static_cast<int>(i % class_count_constant);
  const float target = column == labels[row] ? 1.0f : 0.0f;
  logit_gradients[i] =
      (probabilities[i] - target) / static_cast<float>(batch_size);
}

}  // namespace

void SoftmaxCrossEntropyForward(const float *logits, const int *labels,
                                std::size_t batch_size, float *probabilities,
                                float *mean_loss, CudaStream stream) {
  if (batch_size == 0) {
    return;
  }

  cudaStream_t raw_stream = static_cast<cudaStream_t>(stream);
  cudaMemsetAsync(mean_loss, 0, sizeof(float), raw_stream);

  const auto blocks = BlocksFor(batch_size, softmax_threads_constant);

  SoftmaxForward<<<blocks, softmax_threads_constant, 0, raw_stream>>>(
      logits, labels, batch_size, probabilities, mean_loss,
      class_count_constant);
}

void SoftmaxCrossEntropyBackward(const float *probabilities, const int *labels,
                                 std::size_t batch_size, float *logit_gradients,
                                 CudaStream stream) {
  if (batch_size == 0) {
    return;
  }

  const std::size_t count = batch_size * class_count_constant;
  const auto blocks = BlocksFor(count, softmax_threads_constant);
  SoftmaxCrossEntropyBackwardKernel<<<blocks, softmax_threads_constant, 0,
                                      stream>>>(probabilities, labels,
                                                batch_size, logit_gradients);
}

}  // namespace lab5
