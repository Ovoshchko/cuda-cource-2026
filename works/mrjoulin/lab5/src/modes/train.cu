/**
 * @file train.cu
 * @brief Training loop: one epoch is a shuffle on the host, one upload of
 * the order, augmentation codes and learning rates, and ceil(N / batch)
 * steps queued on the GPU without waiting.
 */

#include "modes/train.h"

// Standard library and the remaining project headers.
#include <algorithm>
#include <cmath>
#include <numeric>

#include "kernels/batch.h"

namespace lab5 {
namespace {

constexpr double pi = 3.14159265358979323846;

int Capacity(const TrainConfig& config, int count) {
  return std::min(config.batch, count);
}

}  // namespace

int EpochsFor(const TrainConfig& config, int count) {
  if (config.epochs > 0) {
    return config.epochs;
  }
  const int batches = (count + config.batch - 1) / config.batch;
  return (default_updates + batches - 1) / batches;
}

Normalization ComputeNormalization(const Dataset& data) {
  Normalization norm;
  const double pixels = static_cast<double>(data.count) * image_pixels;
  for (int c = 0; c < image_channels; ++c) {
    double sum = 0.0;
    double sum_sq = 0.0;
    for (int i = 0; i < data.count; ++i) {
      const std::uint8_t* plane =
          &data.images[static_cast<std::size_t>(i) * image_bytes +
                       c * image_pixels];
      for (int p = 0; p < image_pixels; ++p) {
        sum += plane[p];
        sum_sq += static_cast<double>(plane[p]) * plane[p];
      }
    }
    const double mean = sum / pixels;
    const double var = std::max(0.0, sum_sq / pixels - mean * mean);
    norm.mean[c] = static_cast<float>(mean);
    norm.std[c] = var > 1e-6 ? static_cast<float>(std::sqrt(var)) : 1.0f;
  }
  return norm;
}

// ---------------------------------------------------------------------------
// Trainer
// ---------------------------------------------------------------------------

Trainer::Trainer(const Dataset& train, const TrainConfig& config)
    : config_(config),
      count_(train.count),
      batches_((train.count + config.batch - 1) / config.batch),
      epochs_(EpochsFor(config, train.count)),
      norm_(ComputeNormalization(train)),
      order_(train.count),
      aug_(train.count, AugmentCode(false, 0, 0)),
      lr_(batches_),
      rng_(config.seed),
      cnn_(Capacity(config, train.count), config.algo),
      train_(train, cnn_.Stream()),
      d_order_(train.count),
      d_aug_(train.count),
      d_lr_(batches_),
      d_x_(static_cast<std::size_t>(cnn_.Capacity()) * image_bytes),
      d_batch_labels_(cnn_.Capacity()),
      d_losses_(batches_),
      d_correct_(batches_) {
  std::iota(order_.begin(), order_.end(), 0);
  cnn_.SetParams(InitParams(config.seed));
}

// Linear warm-up over the first warmup_share of the updates, then a cosine
// from the peak down to 0 at the last update.
float Trainer::LearningRate(long long step) const {
  const long long total = static_cast<long long>(epochs_) * batches_;
  const long long warmup =
      std::max(1LL, static_cast<long long>(warmup_share * total));
  if (step < warmup) {
    return config_.lr * static_cast<float>(step + 1) /
           static_cast<float>(warmup);
  }
  const double progress = static_cast<double>(step - warmup) /
                          static_cast<double>(std::max(1LL, total - warmup));
  return static_cast<float>(config_.lr * 0.5 * (1.0 + std::cos(pi * progress)));
}

void Trainer::PrepareEpoch() {
  std::shuffle(order_.begin(), order_.end(), rng_);
  if (config_.augment) {
    std::uniform_int_distribution<int> coin(0, 1);
    std::uniform_int_distribution<int> shift(-max_shift, max_shift);
    for (int& code : aug_) {
      const bool flip = coin(rng_) == 1;
      const int dx = shift(rng_);
      code = AugmentCode(flip, dx, shift(rng_));
    }
  }
  const long long first = static_cast<long long>(epochs_done_) * batches_;
  for (int b = 0; b < batches_; ++b) {
    lr_[b] = LearningRate(first + b);
  }
  const cudaStream_t stream = cnn_.Stream();
  d_order_.CopyFromHost(order_, stream);
  d_aug_.CopyFromHost(aug_, stream);
  d_lr_.CopyFromHost(lr_, stream);
}

void Trainer::QueueStep(int b) {
  const int offset = b * config_.batch;
  const int rows = std::min(config_.batch, count_ - offset);
  GatherBatch(train_.images.Get(), train_.labels.Get(), d_order_.Get() + offset,
              config_.augment ? d_aug_.Get() + offset : nullptr, rows, norm_,
              d_x_.Get(), d_batch_labels_.Get(), cnn_.Stream());
  cnn_.Forward(d_x_.Get(), rows);
  cnn_.Loss(d_batch_labels_.Get(), rows, d_losses_.Get() + b,
            d_correct_.Get() + b);
  cnn_.Backward(d_x_.Get(), d_batch_labels_.Get(), rows);
  cnn_.Update(d_lr_.Get() + b, config_.sgd);
}

void Trainer::RunEpoch() {
  PrepareEpoch();
  for (int b = 0; b < batches_; ++b) {
    QueueStep(b);
  }
  ++epochs_done_;
}

EpochStats Trainer::LastEpoch() {
  const cudaStream_t stream = cnn_.Stream();
  const std::vector<float> losses = d_losses_.CopyToHost(batches_, stream);
  const std::vector<float> correct = d_correct_.CopyToHost(batches_, stream);
  EpochStats stats;
  for (int b = 0; b < batches_; ++b) {
    const int rows = std::min(config_.batch, count_ - b * config_.batch);
    stats.loss += static_cast<double>(losses[b]) * rows / count_;
    stats.accuracy += static_cast<double>(correct[b]) / count_;
  }
  return stats;
}

void Trainer::Synchronize() {
  CUDA_CHECK(cudaStreamSynchronize(cnn_.Stream()));
}

Checkpoint Trainer::Result() {
  Checkpoint checkpoint;
  checkpoint.norm = norm_;
  checkpoint.params = cnn_.Params();
  return checkpoint;
}

}  // namespace lab5
