/**
 * @file eval.h
 * @brief A data set on the GPU and evaluation of the network on it:
 * predictions, mean loss, accuracy and the list of misclassified samples.
 */

#ifndef LAB5_MODES_EVAL_H
#define LAB5_MODES_EVAL_H

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "kernels/batch.h"
#include "kernels/cnn.h"
#include "utils/cuda_utils.h"
#include "utils/data_io.h"

namespace lab5 {

/** Samples per Forward call in eval mode. */
constexpr int eval_batch = 64;

/** Images as bytes and labels as ints, copied to the GPU once. */
struct GpuDataset {
  GpuDataset(const Dataset& data, cudaStream_t stream);

  int count = 0;
  DeviceArray<std::uint8_t> images;
  DeviceInts labels;
};

struct EvalResult {
  std::vector<int> predictions;  // input order
  std::vector<int> errors;       // indices with prediction != label
  double loss = 0.0;             // mean cross-entropy
  double accuracy = 0.0;         // top-1
};

/**
 * Runs the network over the whole set in batches of cnn.Capacity(), without
 * augmentation and without changing the parameters. The error list comes
 * from a mismatch mask and CompactIndices on the GPU.
 */
EvalResult Evaluate(Cnn& cnn, const GpuDataset& data,
                    const Normalization& norm);

}  // namespace lab5

#endif  // LAB5_MODES_EVAL_H
