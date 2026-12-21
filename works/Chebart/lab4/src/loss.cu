#include "kernels.h"
#include "loss.h"
#include "utils.h"

int NumBlocksForFloat4(int n, int block_size) {
  // При n > 0 округляем вверх, чтобы обработать неполный последний блок.
  return (n - 1) / (block_size * floats_per_vector) + 1;
}

void MseLoss::Forward(const float* d_predictions, const float* d_targets,
                      float* d_mse, int batch_size, int block_size,
                      cudaStream_t stream) const {
  const int num_blocks = NumBlocksForFloat4(batch_size, block_size);
  MseForward<<<num_blocks, block_size, 0, stream>>>(
      d_predictions, d_targets, d_squared_errors, batch_size);
  CheckCuda(cudaGetLastError(), "launch MSE forward");

  // Обнуление и редукция идут в одном потоке CUDA.
  CheckCuda(cudaMemsetAsync(d_mse, 0, sizeof(float), stream),
            "zero batch loss");
  ReduceMse<<<num_blocks, block_size, block_size * sizeof(float), stream>>>(
      d_squared_errors, d_mse, batch_size);
  CheckCuda(cudaGetLastError(), "launch MSE reduce");
}

const float* MseLoss::Backward(const float* d_predictions,
                               const float* d_targets, int batch_size,
                               int block_size, cudaStream_t stream) const {
  const int num_blocks = NumBlocksForFloat4(batch_size, block_size);
  MseBackward<<<num_blocks, block_size, 0, stream>>>(
      d_predictions, d_targets, d_prediction_gradients, batch_size);
  CheckCuda(cudaGetLastError(), "launch MSE backward");
  return d_prediction_gradients;
}
