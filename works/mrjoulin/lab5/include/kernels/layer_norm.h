/**
 * @file layer_norm.h
 * @brief LayerNorm over the features of each row, forward and backward.
 *
 * For a row x of F features: mu = (1/F) sum x_j, var = (1/F) sum (x_j - mu)^2
 * (biased), r = 1 / sqrt(var + eps), xhat = (x - mu) r,
 * y = gamma * xhat + beta.
 * Backward with g = gamma * dy:
 *   dx = r (g - mean_j(g) - xhat mean_j(g xhat)),
 *   dgamma = sum over rows of dy xhat,  dbeta = sum over rows of dy.
 */

#ifndef LAB5_KERNELS_LAYER_NORM_H
#define LAB5_KERNELS_LAYER_NORM_H

#include <cuda_runtime.h>

namespace lab5 {

constexpr float layer_norm_eps = 1e-5f;

/**
 * y = LayerNorm(x) for n rows of `features` floats, row-major. Saves the mean
 * and 1/sqrt(var + eps) of every row for the backward pass.
 */
void LayerNormForward(const float* d_x, const float* d_gamma,
                      const float* d_beta, int n, int features, float* d_y,
                      float* d_mean, float* d_rstd, cudaStream_t stream);

/**
 * Gradients from dy and the saved statistics: dx (n x features), dgamma and
 * dbeta (features each, overwritten).
 */
void LayerNormBackward(const float* d_x, const float* d_gamma,
                       const float* d_mean, const float* d_rstd,
                       const float* d_dy, int n, int features, float* d_dx,
                       float* d_dgamma, float* d_dbeta, cudaStream_t stream);

}  // namespace lab5

#endif  // LAB5_KERNELS_LAYER_NORM_H
