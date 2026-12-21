#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>

#include "app/application.h"
#include "app/evaluation.h"
#include "cuda_event.h"
#include "cuda_utils.h"
#include "io/checkpoint.h"
#include "io/cifar100.h"
#include "io/output.h"
#include "kernels/kernels.h"
#include "kernels/preprocess.h"
#include "model/alexnet.h"

namespace lab5 {
namespace {

enum Stage {
  kUploaded,
  kForward,
  kLoss,
  kLogitsDownloaded,
  kLossBackward,
  kModelBackward,
  kUpdated,
  kDownloaded,
  kStageCount
};

struct EpochMetrics {
  Evaluation evaluation;
  double loss_sum = 0.0;
  double prepare_cpu_ms = 0.0;
  double full_step_wall_ms = 0.0;
  double step_ms = 0.0;
  double preprocess_ms = 0.0;
  double upload_ms = 0.0;
  double forward_ms = 0.0;
  double loss_ms = 0.0;
  double loss_backward_ms = 0.0;
  double backward_ms = 0.0;
  double step_update_ms = 0.0;
  double download_ms = 0.0;
  std::size_t batches = 0;
};

struct InputBatch {
  InputBatch(std::size_t capacity, HostStaging staging, bool gpu)
      : raw(AllocateDevice<RawImage>(gpu ? capacity : 0)),
        pinned_raw(AllocatePinned<RawImage>(
            gpu && staging == HostStaging::kPinned ? capacity : 0)),
        pageable_raw(gpu && !pinned_raw ? capacity : 0),
        pinned_images(
            AllocatePinned<float>(!gpu && staging == HostStaging::kPinned
                                      ? capacity * image_elements_constant
                                      : 0)),
        pinned_labels(AllocatePinned<int>(
            staging == HostStaging::kPinned ? capacity : 0)),
        pageable_images(
            gpu || pinned_images ? 0 : capacity * image_elements_constant),
        pageable_labels(pinned_labels ? 0 : capacity),
        images(AllocateDevice<float>(capacity * image_elements_constant)),
        labels(AllocateDevice<int>(capacity)) {}

  float *HostImages() {
    return pinned_images ? pinned_images.get() : pageable_images.data();
  }
  int *HostLabels() {
    return pinned_labels ? pinned_labels.get() : pageable_labels.data();
  }

  RawImage *HostRaw() {
    return pinned_raw ? pinned_raw.get() : pageable_raw.data();
  }

  DeviceBuffer<RawImage> raw;
  PinnedBuffer<RawImage> pinned_raw;
  std::vector<RawImage> pageable_raw;
  PinnedBuffer<float> pinned_images;
  PinnedBuffer<int> pinned_labels;
  std::vector<float> pageable_images;
  std::vector<int> pageable_labels;
  DeviceBuffer<float> images;
  DeviceBuffer<int> labels;
  CudaEvent start, uploaded, ready;
};

void PrepareInput(InputBatch &input, const std::vector<CifarSample> &samples,
                  const std::size_t *indices, std::size_t count,
                  bool normalized, std::uint32_t seed, std::size_t epoch,
                  CudaStream stream, EpochMetrics &metrics) {
  const auto start = std::chrono::steady_clock::now();
  if (input.raw) {
    auto *raw = input.HostRaw();
    for (std::size_t i = 0; i < count; ++i) {
      const auto index = indices[i];
      const auto &sample = samples.at(index);
      std::copy(sample.pixels.begin(), sample.pixels.end(), raw[i].pixels);
      raw[i].transform = MakeTransform(seed, normalized ? epoch : 0, index);
      input.HostLabels()[i] = sample.label;
    }
  } else if (normalized) {
    PrepareNormalizedBatch(samples, indices, count, input.HostImages(),
                           input.HostLabels(), seed, epoch);
  } else {
    PrepareBatch(samples, indices, count, input.HostImages(),
                 input.HostLabels());
  }
  metrics.prepare_cpu_ms += std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - start)
                                .count();

  input.start.Record(stream);
  if (input.raw) {
    CopyCuda(input.raw.get(), input.HostRaw(), count, cudaMemcpyHostToDevice,
             stream);
  } else {
    CopyCuda(input.images.get(), input.HostImages(),
             count * image_elements_constant, cudaMemcpyHostToDevice, stream);
  }
  CopyCuda(input.labels.get(), input.HostLabels(), count,
           cudaMemcpyHostToDevice, stream);
  if (input.raw) {
    input.uploaded.Record(stream);
    PreprocessImages(input.raw.get(), input.images.get(), count, normalized,
                     stream);
  }
  input.ready.Record(stream);
}

class BatchRunner {
 public:
  BatchRunner(std::size_t capacity, CudaStream stream, HostStaging staging,
              bool gpu, bool prefetch = false)
      : stream_(stream),
        first_(capacity, staging, gpu),
        host_logits_(AllocatePinned<float>(capacity * class_count_constant)),
        host_loss_(AllocatePinned<float>(1)),
        probabilities_(AllocateDevice<float>(capacity * class_count_constant)),
        logits_gradient_(
            AllocateDevice<float>(capacity * class_count_constant)),
        loss_(AllocateDevice<float>(1)) {
    if (prefetch) {
      upload_ = MakeCudaStream();
      second_.emplace(capacity, staging, gpu);
    }
  }

  ~BatchRunner() {
    if (upload_) {
      cudaStreamSynchronize(upload_.get());
    }
    cudaStreamSynchronize(stream_);
  }

  EpochMetrics Run(AlexNet &model, const std::vector<CifarSample> &samples,
                   const std::vector<std::size_t> &indices,
                   std::size_t batch_size, float learning_rate, bool normalized,
                   std::uint32_t seed = 0, std::size_t epoch = 0);

 private:
  void Enqueue(AlexNet &model, InputBatch &input, std::size_t count,
               float rate);
  void FinishBatch(InputBatch &input, std::size_t count, bool training,
                   EpochMetrics &metrics);
  void AccumulateTimings(bool training, EpochMetrics &metrics) const;

  CudaStream stream_;
  CudaStreamHandle upload_{nullptr, cudaStreamDestroy};
  InputBatch first_;
  std::optional<InputBatch> second_;
  PinnedBuffer<float> host_logits_;
  PinnedBuffer<float> host_loss_;
  DeviceBuffer<float> probabilities_;
  DeviceBuffer<float> logits_gradient_;
  DeviceBuffer<float> loss_;
  std::array<CudaEvent, kStageCount> events_;
};

EpochMetrics BatchRunner::Run(AlexNet &model,
                              const std::vector<CifarSample> &samples,
                              const std::vector<std::size_t> &indices,
                              std::size_t batch_size, float learning_rate,
                              bool normalized, std::uint32_t seed,
                              std::size_t epoch) {
  EpochMetrics metrics;
  const auto begin = std::chrono::steady_clock::now();
  const auto transfer = upload_ ? upload_.get() : stream_;
  auto prepare = [&](InputBatch &input, std::size_t offset) {
    PrepareInput(input, samples, indices.data() + offset,
                 std::min(batch_size, indices.size() - offset), normalized,
                 seed, epoch, transfer, metrics);
  };

  InputBatch *current = &first_;
  InputBatch *next = second_ ? &*second_ : nullptr;
  for (std::size_t offset = 0; offset < indices.size(); offset += batch_size) {
    const auto count = std::min(batch_size, indices.size() - offset);
    if (!next || offset == 0) {
      prepare(*current, offset);
    }
    if (upload_) {
      current->ready.WaitOn(stream_);
    }
    Enqueue(model, *current, count, learning_rate);

    if (next && offset + count < indices.size()) {
      prepare(*next, offset + count);
    }
    FinishBatch(*current, count, learning_rate > 0.0f, metrics);
    if (next) {
      std::swap(current, next);
    }
  }
  metrics.full_step_wall_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - begin)
                                  .count();
  return metrics;
}

void BatchRunner::FinishBatch(InputBatch &input, std::size_t count,
                              bool training, EpochMetrics &metrics) {
  events_[kDownloaded].Wait();
  if (!std::isfinite(host_loss_.get()[0])) {
    throw std::runtime_error("Cross-entropy loss is not finite");
  }
  metrics.loss_sum += static_cast<double>(host_loss_.get()[0]) * count;
  AccumulateEvaluation(host_logits_.get(), input.HostLabels(), count,
                       metrics.evaluation);
  const auto &uploaded = input.raw ? input.uploaded : input.ready;
  const float upload_ms = uploaded.MillisecondsSince(input.start);
  if (input.raw) {
    const auto elapsed = input.ready.MillisecondsSince(uploaded);
    metrics.preprocess_ms += elapsed;
    metrics.step_ms += elapsed;
  }
  metrics.upload_ms += upload_ms;
  metrics.step_ms += upload_ms;
  AccumulateTimings(training, metrics);
}

void BatchRunner::Enqueue(AlexNet &model, InputBatch &input, std::size_t count,
                          float learning_rate) {
  const bool training = learning_rate > 0.0f;
  events_[kUploaded].Record(stream_);
  const auto *logits = model.Forward(input.images.get(), count);
  events_[kForward].Record(stream_);
  SoftmaxCrossEntropyForward(logits, input.labels.get(), count,
                             probabilities_.get(), loss_.get(), stream_);
  events_[kLoss].Record(stream_);
  CopyCuda(host_logits_.get(), logits, count * class_count_constant,
           cudaMemcpyDeviceToHost, stream_);
  events_[kLogitsDownloaded].Record(stream_);
  if (training) {
    SoftmaxCrossEntropyBackward(probabilities_.get(), input.labels.get(), count,
                                logits_gradient_.get(), stream_);
    events_[kLossBackward].Record(stream_);
    model.Backward(logits_gradient_.get());
    events_[kModelBackward].Record(stream_);
    model.Step(learning_rate);
    events_[kUpdated].Record(stream_);
  }

  CopyCuda(host_loss_.get(), loss_.get(), 1, cudaMemcpyDeviceToHost, stream_);
  events_[kDownloaded].Record(stream_);
}

void BatchRunner::AccumulateTimings(bool training,
                                    EpochMetrics &metrics) const {
  const auto elapsed = [this](Stage start, Stage stop) {
    return events_[stop].MillisecondsSince(events_[start]);
  };
  metrics.step_ms += elapsed(kUploaded, kDownloaded);
  metrics.forward_ms += elapsed(kUploaded, kForward);
  metrics.loss_ms += elapsed(kForward, kLoss);
  if (training) {
    metrics.loss_backward_ms += elapsed(kLogitsDownloaded, kLossBackward);
    metrics.backward_ms += elapsed(kLossBackward, kModelBackward);
    metrics.step_update_ms += elapsed(kModelBackward, kUpdated);
  }
  metrics.download_ms +=
      elapsed(kLoss, kLogitsDownloaded) +
      elapsed(training ? kUpdated : kLogitsDownloaded, kDownloaded);
  ++metrics.batches;
}

void PrintMetrics(const char *split, std::size_t epoch,
                  const EpochMetrics &metrics) {
  const auto count = metrics.evaluation.predictions.size();
  if (count == 0) {
    return;
  }
  const auto batches = metrics.batches;
  std::cout << split << " epoch=" << epoch << " samples=" << count
            << " loss=" << metrics.loss_sum / count
            << " accuracy=" << metrics.evaluation.Accuracy()
            << " prepare_cpu_ms=" << metrics.prepare_cpu_ms / batches
            << " full_step_wall_ms=" << metrics.full_step_wall_ms / batches
            << " step_ms=" << metrics.step_ms / batches
            << " step_total_ms=" << metrics.step_ms
            << " h2d_ms=" << metrics.upload_ms / batches
            << " preprocess_gpu_ms=" << metrics.preprocess_ms / batches
            << " forward_ms=" << metrics.forward_ms / batches
            << " loss_ms=" << metrics.loss_ms / batches
            << " loss_backward_ms=" << metrics.loss_backward_ms / batches
            << " backward_ms=" << metrics.backward_ms / batches
            << " update_ms=" << metrics.step_update_ms / batches
            << " d2h_ms=" << metrics.download_ms / batches << '\n';
}

void ReportErrors(const std::vector<int> &mask,
                  const std::filesystem::path &output, CudaStream stream) {
  auto device_mask = AllocateDevice<int>(mask.size());
  CopyCuda(device_mask.get(), mask.data(), mask.size(), cudaMemcpyHostToDevice,
           stream);
  CudaEvent start;
  CudaEvent end;
  start.Record(stream);
  const auto errors = CompactErrors(device_mask.get(), mask.size(), stream);
  end.Record(stream);
  end.Wait();
  std::cout << "errors=" << errors.size()
            << " scan_compaction_ms=" << end.MillisecondsSince(start) << '\n';
  if (!output.empty()) {
    WriteErrorIndices(output, errors);
  }
}

void PrintSettings(const TrainingOptions &options, std::size_t capacity,
                   std::size_t validation_count) {
  std::cout << "seed=" << options.seed << " batch_size=" << capacity
            << " epochs=" << options.epochs
            << " learning_rate=" << options.learning_rate
            << " momentum=" << options.momentum
            << " weight_decay=" << options.weight_decay
            << " gpu_preprocess=" << options.gpu_preprocess
            << " autotune=" << options.autotune
            << " prefetch=" << options.prefetch
            << " augment=" << options.augment << " staging="
            << (options.staging == HostStaging::kPinned ? "pinned" : "pageable")
            << " validation_count=" << validation_count;
  if (options.cosine_min_lr) {
    std::cout << " cosine_min_lr=" << *options.cosine_min_lr;
  }
  if (options.lr_drop_after && options.lr_after_drop) {
    std::cout << " lr_drop_after=" << *options.lr_drop_after
              << " lr_after_drop=" << *options.lr_after_drop;
  }
  std::cout << '\n';
}

void TrainEpochs(const std::vector<CifarSample> &samples,
                 const std::filesystem::path &checkpoint,
                 const TrainingOptions &options, DatasetSplit &split,
                 std::size_t capacity, CudaStream stream, AlexNet &model,
                 BatchRunner &runner) {
  std::mt19937 random(options.seed);

  PrintSettings(options, capacity, split.validation.size());
  CudaEvent start;
  CudaEvent end;
  CudaEvent epoch_start;
  CudaEvent epoch_end;
  std::size_t best_epoch = 0, best_correct = 0;
  std::vector<float> best_parameters;
  start.Record(stream);
  for (std::size_t epoch = 0; epoch < options.epochs; ++epoch) {
    const float rate = options.LearningRate(epoch);
    epoch_start.Record(stream);
    std::shuffle(split.train.begin(), split.train.end(), random);
    const auto train = runner.Run(model, samples, split.train, capacity, rate,
                                  options.augment, options.seed, epoch + 1);
    const auto validation = runner.Run(model, samples, split.validation,
                                       capacity, 0.0f, options.augment);
    epoch_end.Record(stream);
    epoch_end.Wait();
    if (!split.validation.empty() &&
        (best_epoch == 0 || validation.evaluation.correct > best_correct)) {
      best_epoch = epoch + 1;
      best_correct = validation.evaluation.correct;
      best_parameters = model.GetParameters();
    }
    PrintMetrics("train", epoch + 1, train);
    PrintMetrics("validation", epoch + 1, validation);
    std::cout << "epoch_timing epoch=" << epoch + 1 << " learning_rate=" << rate
              << " epoch_stream_ms=" << epoch_end.MillisecondsSince(epoch_start)
              << '\n';
  }
  end.Record(stream);
  end.Wait();
  std::cout << "training_stream_ms=" << end.MillisecondsSince(start) << '\n';
  if (best_epoch == 0) {
    best_epoch = options.epochs;
    best_parameters = model.GetParameters();
  }
  std::cout << "checkpoint_epoch=" << best_epoch << '\n';
  WriteCheckpoint(checkpoint, best_parameters, options.augment);
}

}  // namespace

void RunTraining(const std::vector<CifarSample> &samples,
                 const std::filesystem::path &checkpoint,
                 const TrainingOptions &options) {
  const auto validation_count = options.validation_count.value_or(
      samples.size() / validation_divisor_constant);
  auto split =
      SplitTrainingData(samples.size(), validation_count, options.seed);
  const auto capacity = std::min(options.batch_size, samples.size());
  auto stream = MakeCudaStream();
  AlexNet model(capacity, options.seed, stream.get(), options.momentum,
                options.weight_decay, options.autotune);
  BatchRunner runner(capacity, stream.get(), options.staging,
                     options.gpu_preprocess, options.prefetch);
  TrainEpochs(samples, checkpoint, options, split, capacity, stream.get(),
              model, runner);
}

void RunEvaluation(const std::vector<CifarSample> &samples,
                   const std::vector<float> &parameters,
                   const std::filesystem::path &output,
                   const std::filesystem::path &errors_output,
                   std::size_t batch_size, HostStaging staging, bool normalized,
                   bool gpu_preprocess) {
  const auto capacity = std::min(batch_size, samples.size());
  auto stream = MakeCudaStream();
  AlexNet model(capacity, TrainingOptions{}.seed, stream.get());
  model.SetParameters(parameters);
  BatchRunner runner(capacity, stream.get(), staging, gpu_preprocess);
  std::vector<std::size_t> indices(samples.size());
  std::iota(indices.begin(), indices.end(), std::size_t{0});
  const auto metrics =
      runner.Run(model, samples, indices, capacity, 0.0f, normalized);
  PrintMetrics("test", 0, metrics);
  ReportErrors(metrics.evaluation.error_mask, errors_output, stream.get());
  WritePredictions(output, metrics.evaluation.predictions);
}

}  // namespace lab5
