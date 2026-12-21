#pragma once

#include <cstddef>
#include <vector>

#include "cuda_stream.h"

namespace lab5 {

// All pointer arguments refer to device buffers owned by the caller.
// LayerNorm operates per row, caching the mean and inverse standard deviation.
void LayerNormForward(const float *input, const float *gamma, const float *beta,
                      std::size_t rows, std::size_t features, float epsilon,
                      float *output, float *mean, float *inverse_stddev,
                      CudaStream stream);
// Temporary storage for two FP32 matrices of partial gradients, in bytes.
std::size_t LayerNormWorkspaceBytes(std::size_t rows, std::size_t features);
// Overwrite all gradients, summing parameter gradients across rows.
void LayerNormBackward(const float *input, const float *gamma,
                       const float *output_gradients, const float *mean,
                       const float *inverse_stddev, std::size_t rows,
                       std::size_t features, float *input_gradients,
                       float *gamma_gradients, float *beta_gradients,
                       CudaStream stream, void *workspace = nullptr,
                       std::size_t workspace_bytes = 0);

// Compute probabilities and one mean loss scalar from logits [batch_size, 100].
void SoftmaxCrossEntropyForward(const float *logits, const int *labels,
                                std::size_t batch_size, float *probabilities,
                                float *mean_loss, CudaStream stream);
// Differentiate the mean loss with respect to the logits [batch_size, 100].
void SoftmaxCrossEntropyBackward(const float *probabilities, const int *labels,
                                 std::size_t batch_size, float *logit_gradients,
                                 CudaStream stream);

// Sum mask elements before each index. Every mask element must be 0 or 1.
void ExclusiveScan(const int *mask, std::size_t count, std::size_t *offsets,
                   CudaStream stream);
// Scatter only the entries with mask[i] == 1, using their exclusive offsets.
void ScatterErrors(const int *mask, const std::size_t *offsets,
                   std::size_t count, std::size_t *indices, CudaStream stream);
// Return the exact list of error positions in input order on the host.
std::vector<std::size_t> CompactErrors(const int *mask, std::size_t count,
                                       CudaStream stream);

}  // namespace lab5
