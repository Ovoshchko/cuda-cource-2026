#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "io/checkpoint.h"
#include "io/cifar100.h"
#include "kernels/kernels.h"
#include "kernels/preprocess.h"
#include "model/alexnet.h"
#include "test_tools.h"

namespace {

using namespace lab5;
using namespace lab5::test;

constexpr std::size_t rows_constant = 2;
constexpr std::size_t logits_constant = rows_constant * class_count_constant;

std::vector<float> MakeImages() {
  std::vector<float> images(rows_constant * image_elements_constant);
  for (std::size_t i = 0; i < images.size(); ++i) {
    images[i] = 0.5f + 0.45f * std::sin(i * 0.17f);
  }
  return images;
}

struct Probe {
  explicit Probe(CudaStream stream)
      : stream(stream),
        images(Upload(host_images, stream)),
        labels(Upload(host_labels, stream)) {}

  float Loss(AlexNet &model) const {
    ForwardLoss(model);
    return Download(loss.get(), 1, stream).front();
  }

  const float *ForwardLoss(AlexNet &model) const {
    const auto *logits = model.Forward(images.get(), rows_constant);
    SoftmaxCrossEntropyForward(logits, labels.get(), rows_constant,
                               probabilities.get(), loss.get(), stream);
    return logits;
  }

  void Backward(AlexNet &model) const {
    SoftmaxCrossEntropyBackward(probabilities.get(), labels.get(),
                                rows_constant, dx.get(), stream);
    model.Backward(dx.get());
  }

  CudaStream stream;
  const std::vector<float> host_images = MakeImages();
  const std::vector<int> host_labels{7, 41};
  DeviceBuffer<float> images;
  DeviceBuffer<int> labels;
  DeviceBuffer<float> probabilities = AllocateDevice<float>(logits_constant);
  DeviceBuffer<float> loss = AllocateDevice<float>(1);
  DeviceBuffer<float> dx = AllocateDevice<float>(logits_constant);
};

std::vector<std::size_t> SelectProbes(const std::vector<float> &gradients) {
  const auto buckets = std::min<std::size_t>(12, gradients.size());
  std::vector<std::size_t> indices;
  for (std::size_t bucket = 0; bucket < buckets; ++bucket) {
    const auto start = gradients.begin() + bucket * gradients.size() / buckets;
    const auto end =
        gradients.begin() + (bucket + 1) * gradients.size() / buckets;
    const auto peak = std::max_element(start, end, [](float left, float right) {
      return std::abs(left) < std::abs(right);
    });
    indices.push_back(static_cast<std::size_t>(peak - gradients.begin()));
  }
  return indices;
}

void CheckGradients(AlexNet &model, const Probe &probe, float base_loss) {
  const auto parameters = model.GetParameters();
  const auto gradients = model.GetGradients();
  if (parameters.empty() || parameters.size() != gradients.size() ||
      !std::all_of(gradients.begin(), gradients.end(),
                   [](float value) { return std::isfinite(value); })) {
    throw std::runtime_error("Expected finite gradients in parameter order");
  }
  auto perturbed = parameters;
  std::size_t checked = 0;
  std::size_t nonzero = 0;
  for (const auto i : SelectProbes(gradients)) {
    const float h = 1e-3f * std::max(1.0f, std::abs(parameters[i]));
    perturbed[i] = parameters[i] + h;
    model.SetParameters(perturbed);
    const auto plus = probe.Loss(model);
    perturbed[i] = parameters[i] - h;
    model.SetParameters(perturbed);
    const auto minus = probe.Loss(model);
    perturbed[i] = parameters[i];

    const auto numerical = (plus - minus) / (2 * h);
    const auto tolerance = 0.003f + 0.06f * std::abs(numerical);
    if (std::abs(plus + minus - 2 * base_loss) / h > 4 * tolerance) {
      std::cerr << "Skipping nonsmooth parameter " << i << '\n';
      continue;
    }
    if (!std::isfinite(numerical) ||
        std::abs(gradients[i] - numerical) > tolerance) {
      throw std::runtime_error("Gradient mismatch at parameter " +
                               std::to_string(i));
    }
    nonzero += std::abs(numerical) > 1e-4f;
    ++checked;
  }
  model.SetParameters(parameters);
  if (nonzero == 0) {
    throw std::runtime_error("No nonzero smooth parameter gradient checked");
  }
  std::cerr << "Model finite differences passed for " << checked
            << " parameters\n";
}

void WriteSnapshot(AlexNet &model, const Probe &probe, const float *logits,
                   const std::filesystem::path &checkpoint) {
  const auto activations = model.GetActivations();
  if (activations.empty()) {
    throw std::runtime_error("Expected intermediate activations from AlexNet");
  }
  WriteCheckpoint(checkpoint, model.GetParameters());
  std::cout << "case model " << rows_constant << ' ' << class_count_constant
            << '\n';
  PrintValues("input", probe.host_images);
  PrintValues("labels", probe.host_labels);
  PrintValues("logits", Download(logits, logits_constant, probe.stream));
  PrintValues("loss", Download(probe.loss.get(), 1, probe.stream));
  for (const auto &activation : activations) {
    PrintValues("shape." + activation.name, activation.shape);
    PrintValues("activation." + activation.name, activation.values);
  }
}

void CheckPinnedTransfer(AlexNet &model, const Probe &probe, float loss) {
  const auto expected = model.GetGradients();
  auto images = AllocatePinned<float>(probe.host_images.size());
  auto labels = AllocatePinned<int>(probe.host_labels.size());
  std::copy(probe.host_images.begin(), probe.host_images.end(), images.get());
  std::copy(probe.host_labels.begin(), probe.host_labels.end(), labels.get());
  CopyCuda(probe.images.get(), images.get(), probe.host_images.size(),
           cudaMemcpyHostToDevice, probe.stream);
  CopyCuda(probe.labels.get(), labels.get(), probe.host_labels.size(),
           cudaMemcpyHostToDevice, probe.stream);
  const float actual_loss = probe.Loss(model);
  probe.Backward(model);
  const auto actual = model.GetGradients();
  if (!std::isfinite(actual_loss) || std::abs(loss - actual_loss) > 1e-5f ||
      actual.size() != expected.size()) {
    throw std::runtime_error("Pinned staging changed loss or gradient shape");
  }
  for (std::size_t i = 0; i < expected.size(); ++i) {
    const float tolerance = 3e-5f + 2e-4f * std::abs(expected[i]);
    if (!std::isfinite(expected[i]) || !std::isfinite(actual[i]) ||
        std::abs(expected[i] - actual[i]) > tolerance) {
      throw std::runtime_error("Staging gradient mismatch at " +
                               std::to_string(i));
    }
  }
  std::cerr << "Pageable/pinned loss and " << actual.size()
            << " gradients match\n";
}

void ExportReference(const std::filesystem::path &directory,
                     std::size_t samples, std::size_t epochs,
                     std::uint32_t seed) {
  auto stream = MakeCudaStream();
  AlexNet model(1, seed, stream.get());
  WriteCheckpoint(directory / "initial.ckpt", model.GetParameters());
  auto split =
      SplitTrainingData(samples, samples / validation_divisor_constant, seed);
  std::mt19937 random(seed);
  std::ofstream order;
  order.exceptions(std::ios::failbit | std::ios::badbit);
  order.open(directory / "order.txt");
  const auto write_indices = [&order](const auto &indices) {
    for (auto index : indices) {
      order << index << ' ';
    }
    order << '\n';
  };
  write_indices(split.validation);
  for (std::size_t epoch = 0; epoch < epochs; ++epoch) {
    std::shuffle(split.train.begin(), split.train.end(), random);
    write_indices(split.train);
  }
  order.close();
}

void CheckPreprocessing(CudaStream stream) {
  constexpr std::size_t n = 7;
  const std::size_t indices[n]{6, 2, 4, 3, 0, 5, 1};
  std::vector<CifarSample> samples(n);
  std::vector<RawImage> raw(n);
  std::vector<float> expected(n * image_elements_constant);
  int labels[n];
  auto output = AllocateDevice<float>(expected.size());
  for (std::size_t i = 0; i < n; ++i) {
    auto &pixels = samples[indices[i]].pixels;
    for (int j = 0; j < image_elements_constant; ++j) {
      pixels[j] = (j * 17 + i) % 256;
    }
    std::copy(pixels.begin(), pixels.end(), raw[i].pixels);
  }
  for (int epoch : {-1, 0, 3}) {
    if (epoch < 0) {
      PrepareBatch(samples, indices, n, expected.data(), labels);
    } else {
      PrepareNormalizedBatch(samples, indices, n, expected.data(), labels, 42,
                             epoch);
    }
    for (std::size_t i = 0; i < n; ++i) {
      raw[i].transform = MakeTransform(42, std::max(0, epoch), indices[i]);
    }
    auto input = Upload(raw, stream);
    PreprocessImages(input.get(), output.get(), n, epoch >= 0, stream);
    const auto actual = Download(output.get(), expected.size(), stream);
    for (std::size_t i = 0; i < expected.size(); ++i) {
      if (!(std::abs(actual[i] - expected[i]) <= 1e-6f)) {
        throw std::runtime_error("GPU preprocessing mismatch at " +
                                 std::to_string(i));
      }
    }
  }
}

void CheckModel(const std::filesystem::path &snapshot) {
  auto stream = MakeCudaStream();
  CheckPreprocessing(stream.get());
  AlexNet model(rows_constant, default_seed_constant, stream.get());
  Probe probe(stream.get());
  CudaEvent start, forward_end, backward_start, end;
  start.Record(stream.get());
  const auto *logits = probe.ForwardLoss(model);
  forward_end.Record(stream.get());
  if (!snapshot.empty()) {
    WriteSnapshot(model, probe, logits, snapshot);
  }
  backward_start.Record(stream.get());
  probe.Backward(model);
  end.Record(stream.get());
  end.Wait();
  const auto loss = Download(probe.loss.get(), 1, stream.get()).front();
  if (!std::isfinite(loss)) {
    throw std::runtime_error("Model loss is not finite");
  }
  std::cerr << "model_forward_loss_ms=" << forward_end.MillisecondsSince(start)
            << " model_backward_ms=" << end.MillisecondsSince(backward_start)
            << '\n';
  CheckPinnedTransfer(model, probe, loss);
  CheckGradients(model, probe, loss);
}

void FillBenchmarkBatch(std::vector<float> &images, std::vector<int> &labels) {
  const auto batch = labels.size();
  const auto examples = MakeImages();
  for (std::size_t row = 0; row < batch; ++row) {
    std::copy_n(examples.data() + row % rows_constant * image_elements_constant,
                image_elements_constant,
                images.data() + row * image_elements_constant);
    labels[row] = row % rows_constant == 0 ? 7 : 41;
  }
}

enum { kStart, kForward, kLoss, kLossBackward, kBackward, kStep, kEvents };

void PrintBenchmark(std::size_t batch, int repeats, int warmup,
                    float final_loss, const std::array<double, kEvents> &totals,
                    double total_ms) {
  if (!std::isfinite(final_loss)) {
    throw std::runtime_error("Benchmark loss is not finite");
  }
  std::cout << "batch_size=" << batch << " warmup=" << warmup
            << " repeats=" << repeats << " final_loss=" << final_loss
            << " forward_ms=" << totals[kForward] / repeats
            << " loss_ms=" << totals[kLoss] / repeats
            << " loss_backward_ms=" << totals[kLossBackward] / repeats
            << " backward_ms=" << totals[kBackward] / repeats
            << " update_ms=" << totals[kStep] / repeats
            << " gpu_step_ms=" << total_ms / repeats
            << " images_per_second=" << 1000.0 * batch * repeats / total_ms
            << '\n';
}

void BenchmarkStep(AlexNet &model, std::size_t batch, const float *images,
                   const int *labels, float *probabilities, float *loss,
                   float *gradients, CudaStream stream,
                   std::array<CudaEvent, kEvents> &events) {
  events[kStart].Record(stream);
  const float *logits = model.Forward(images, batch);
  events[kForward].Record(stream);
  SoftmaxCrossEntropyForward(logits, labels, batch, probabilities, loss,
                             stream);
  events[kLoss].Record(stream);
  SoftmaxCrossEntropyBackward(probabilities, labels, batch, gradients, stream);
  events[kLossBackward].Record(stream);
  model.Backward(gradients);
  events[kBackward].Record(stream);
  model.Step(0.01f);
  events[kStep].Record(stream);
  events[kStep].Wait();
}

void BenchmarkModel(std::size_t batch, int repeats) {
  constexpr int warmup_constant = 5;
  if (batch == 0 || repeats <= 0) {
    throw std::invalid_argument(
        "Benchmark requires positive batch size and repeats");
  }

  auto stream = MakeCudaStream();
  AlexNet model(batch, default_seed_constant, stream.get());
  std::vector<float> images(batch * image_elements_constant);
  std::vector<int> labels(batch);
  FillBenchmarkBatch(images, labels);
  const auto gpu_images = Upload(images, stream.get());
  const auto gpu_labels = Upload(labels, stream.get());
  auto probabilities = AllocateDevice<float>(batch * class_count_constant);
  auto loss = AllocateDevice<float>(1);
  auto gradients = AllocateDevice<float>(batch * class_count_constant);

  std::array<CudaEvent, kEvents> events;
  std::array<double, kEvents> totals{};
  double total_ms = 0.0;

  for (int i = -warmup_constant; i < repeats; ++i) {
    BenchmarkStep(model, batch, gpu_images.get(), gpu_labels.get(),
                  probabilities.get(), loss.get(), gradients.get(),
                  stream.get(), events);

    if (i >= 0) {
      for (std::size_t stage = 1; stage < events.size(); ++stage) {
        totals[stage] += events[stage].MillisecondsSince(events[stage - 1]);
      }
      total_ms += events[kStep].MillisecondsSince(events[kStart]);
    }
  }

  const float final_loss = Download(loss.get(), 1, stream.get()).front();
  PrintBenchmark(batch, repeats, warmup_constant, final_loss, totals, total_ms);
}

}  // namespace

int main(int argc, char **argv) {
  try {
    if (argc == 1) {
      CheckModel({});
    } else if (argc == 3 && std::string_view(argv[1]) == "--snapshot") {
      CheckModel(argv[2]);
    } else if (argc == 6 && std::string_view(argv[1]) == "--export-reference") {
      ExportReference(argv[2], std::stoull(argv[3]), std::stoull(argv[4]),
                      std::stoul(argv[5]));
    } else if (argc == 4 && std::string_view(argv[1]) == "--benchmark") {
      BenchmarkModel(std::stoull(argv[2]), std::stoi(argv[3]));
    } else {
      throw std::invalid_argument(
          "Usage: model_check [--snapshot WEIGHTS | --benchmark BATCH REPEATS "
          "| "
          "--export-reference DIR SAMPLES EPOCHS SEED]");
    }
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
