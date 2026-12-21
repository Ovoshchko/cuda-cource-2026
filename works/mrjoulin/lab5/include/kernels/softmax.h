/**
 * @file softmax.h
 * @brief Row-wise softmax with cross-entropy from logits, and its fused
 * backward.
 *
 * For a row z of C logits with label t: m = max_j z_j,
 * lse = m + log(sum_j exp(z_j - m)), p_j = exp(z_j - lse),
 * loss = lse - z_t (never log of a rounded probability).
 * Backward of the batch mean loss: dz_j = (p_j - [j == t]) / n.
 */

#ifndef LAB5_KERNELS_SOFTMAX_H
#define LAB5_KERNELS_SOFTMAX_H

#include <cuda_runtime.h>

namespace lab5 {

/**
 * For n rows of `classes` logits: probabilities, the loss of every row, the
 * predicted class (first index of the maximum) and 1 or 0 for a correct
 * prediction.
 */
void SoftmaxCrossEntropy(const float* d_logits, const int* d_labels, int n,
                         int classes, float* d_probs, float* d_row_loss,
                         int* d_pred, float* d_correct, cudaStream_t stream);

/** dz = (p - onehot(label)) / n from the probabilities of the forward pass. */
void SoftmaxCrossEntropyBackward(const float* d_probs, const int* d_labels,
                                 int n, int classes, float* d_dlogits,
                                 cudaStream_t stream);

}  // namespace lab5

#endif  // LAB5_KERNELS_SOFTMAX_H
