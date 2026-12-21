/**
 * @file run_helpers.cpp
 * @brief Timing, device setup and log lines of the submission modes.
 */

#include "utils/run_helpers.h"

// CUDA runtime, standard library and the remaining project headers.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <vector>

#include "kernels/cnn.h"
#include "utils/cuda_utils.h"
#include "utils/errors.h"

namespace lab5 {
namespace {

constexpr double mib = 1024.0 * 1024.0;

int MostFrequentClass(const Dataset& data) {
  std::vector<int> counts(class_count, 0);
  for (const int label : data.labels) {
    ++counts[label];
  }
  return static_cast<int>(std::max_element(counts.begin(), counts.end()) -
                          counts.begin());
}

double ShareOf(const Dataset& data, int label) {
  return static_cast<double>(
             std::count(data.labels.begin(), data.labels.end(), label)) /
         data.count;
}

}  // namespace

double MsSince(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

void InitDevice() {
  int device_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&device_count));
  if (device_count == 0) {
    throw RuntimeFailure("no CUDA device found");
  }
  CUDA_CHECK(cudaFree(nullptr));
}

void PrintTrainHeader(Trainer& trainer, const Dataset& train,
                      const Dataset* val, const TrainConfig& config) {
  std::printf(
      "train samples=%d val_samples=%d batch=%d batches_per_epoch=%d "
      "epochs=%d lr=%g momentum=%g wd=%g seed=%u augment=%s algo=%s\n",
      train.count, val != nullptr ? val->count : 0, config.batch,
      trainer.BatchesPerEpoch(), trainer.Epochs(),
      static_cast<double>(config.lr), static_cast<double>(config.sgd.momentum),
      static_cast<double>(config.sgd.weight_decay), config.seed,
      config.augment ? "on" : "off", ConvAlgoName(config.algo));
  const Normalization& norm = trainer.Norm();
  std::printf("normalization mean=%.3f,%.3f,%.3f std=%.3f,%.3f,%.3f\n",
              norm.mean[0], norm.mean[1], norm.mean[2], norm.std[0],
              norm.std[1], norm.std[2]);
  const Cnn& cnn = trainer.Net();
  std::printf("params=%zu device_mib network=%.1f (workspace %.1f) data=%.1f\n",
              ParamCount(), cnn.DeviceBytes() / mib, cnn.WorkspaceBytes() / mib,
              static_cast<double>(train.images.size()) / mib);
}

void PrintBaselines(Trainer& trainer, const Dataset& train, const Dataset* val,
                    const GpuDataset* val_gpu) {
  const int label = MostFrequentClass(train);
  std::printf("baseline const class=%d train_acc=%.4f", label,
              ShareOf(train, label));
  if (val != nullptr) {
    std::printf(" val_acc=%.4f", ShareOf(*val, label));
    const EvalResult untrained =
        Evaluate(trainer.Net(), *val_gpu, trainer.Norm());
    std::printf("\nuntrained val_loss=%.4f val_acc=%.4f", untrained.loss,
                untrained.accuracy);
  }
  std::printf("\n");
}

void PrintEpoch(int epoch, const EpochStats& stats, Trainer& trainer,
                const GpuDataset* val_gpu, double elapsed_s) {
  std::printf("epoch %d train_loss=%.4f train_acc=%.4f", epoch, stats.loss,
              stats.accuracy);
  if (val_gpu != nullptr) {
    const EvalResult val = Evaluate(trainer.Net(), *val_gpu, trainer.Norm());
    std::printf(" val_loss=%.4f val_acc=%.4f", val.loss, val.accuracy);
  }
  std::printf(" time_s=%.1f\n", elapsed_s);
  std::fflush(stdout);
}

}  // namespace lab5
