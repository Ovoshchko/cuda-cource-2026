/**
 * @file run_helpers.h
 * @brief Timing, device setup and log lines of the submission modes.
 */

#ifndef LAB5_UTILS_RUN_HELPERS_H
#define LAB5_UTILS_RUN_HELPERS_H

#include <chrono>
#include <memory>

#include "modes/eval.h"
#include "modes/train.h"
#include "utils/data_io.h"

namespace lab5 {

using Clock = std::chrono::steady_clock;

double MsSince(Clock::time_point start);

/** Creates the CUDA context, so that its cost is not counted as training. */
void InitDevice();

/** Sizes, settings and device memory of the run. */
void PrintTrainHeader(Trainer& trainer, const Dataset& train,
                      const Dataset* val, const TrainConfig& config);

/**
 * Accuracy of always predicting the most frequent training class (the
 * smaller class on ties), then loss and accuracy of the untrained network.
 */
void PrintBaselines(Trainer& trainer, const Dataset& train, const Dataset* val,
                    const GpuDataset* val_gpu);

/**
 * Training statistics of the epoch and, with a validation set, loss and
 * accuracy on it (evaluated here).
 */
void PrintEpoch(int epoch, const EpochStats& stats, Trainer& trainer,
                const GpuDataset* val_gpu, double elapsed_s);

}  // namespace lab5

#endif  // LAB5_UTILS_RUN_HELPERS_H
