/**
 * @file train.h
 * @brief Mini-batch training loop: shuffling, augmentation, learning-rate
 * schedule, per-epoch statistics.
 */

#ifndef LAB5_MODES_TRAIN_H
#define LAB5_MODES_TRAIN_H

#include <cstdint>
#include <random>
#include <vector>

#include "kernels/cnn.h"
#include "kernels/conv.h"
#include "modes/eval.h"
#include "utils/cuda_utils.h"
#include "utils/data_io.h"

namespace lab5 {

constexpr int default_batch = 64;
constexpr float default_lr = 0.02f;
constexpr std::uint32_t default_seed = 2026;
/**
 * Without --epochs: whole epochs until at least this many updates, so that a
 * set of a few hundred images trains as long as a large one.
 */
constexpr int default_updates = 1500;
/** Training stops after the epoch that crosses this many seconds. */
constexpr double default_time_limit = 40.0;
/** Share of the updates with a linear learning-rate warm-up. */
constexpr double warmup_share = 0.05;

struct TrainConfig {
  int batch = default_batch;
  int epochs = 0;  // 0: enough epochs for default_updates
  float lr = default_lr;
  SgdConfig sgd;
  std::uint32_t seed = default_seed;
  bool augment = false;
  ConvAlgo algo = ConvAlgo::Auto;
  double time_limit = default_time_limit;  // seconds, 0 for none
};

/** Number of epochs for a training set of `count` samples. */
int EpochsFor(const TrainConfig& config, int count);

/** Per-channel mean and std of the pixels; std 1 for a constant channel. */
Normalization ComputeNormalization(const Dataset& data);

struct EpochStats {
  double loss = 0.0;      // mean over the samples of the epoch
  double accuracy = 0.0;  // top-1 on the augmented training batches
};

/**
 * Trains the network on a fixed training set. Every epoch shuffles the set
 * (std::mt19937 with the config seed), draws augmentation codes if enabled
 * and runs ceil(N / batch) updates; the last batch has N - batch *
 * (ceil(N / batch) - 1) samples and its loss is averaged over them. The
 * learning rate rises linearly over the first 5% of the updates and then
 * follows a cosine down to 0 at the last update.
 */
class Trainer {
 public:
  Trainer(const Dataset& train, const TrainConfig& config);

  int BatchesPerEpoch() const { return batches_; }
  int Epochs() const { return epochs_; }
  Cnn& Net() { return cnn_; }
  const Normalization& Norm() const { return norm_; }
  const GpuDataset& TrainSet() const { return train_; }

  /** Queues one epoch on the GPU. Returns before it finishes. */
  void RunEpoch();
  /** Waits for the GPU and returns the statistics of the last epoch. */
  EpochStats LastEpoch();
  void Synchronize();

  Checkpoint Result();

 private:
  void PrepareEpoch();
  void QueueStep(int b);
  float LearningRate(long long step) const;

  TrainConfig config_;
  int count_ = 0;
  int batches_ = 0;
  int epochs_ = 0;
  int epochs_done_ = 0;
  Normalization norm_;
  std::vector<int> order_;
  std::vector<int> aug_;
  std::vector<float> lr_;
  std::mt19937 rng_;

  Cnn cnn_;
  GpuDataset train_;
  DeviceInts d_order_;
  DeviceInts d_aug_;
  DeviceFloats d_lr_;  // learning rate of every update of the epoch
  DeviceFloats d_x_;
  DeviceInts d_batch_labels_;
  DeviceFloats d_losses_;  // mean loss of every batch of the epoch
  DeviceFloats d_correct_;
};

}  // namespace lab5

#endif  // LAB5_MODES_TRAIN_H
