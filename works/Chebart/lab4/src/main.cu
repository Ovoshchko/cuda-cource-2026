#include <algorithm>
#include <chrono>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "loss.h"
#include "model.h"
#include "utils.h"

namespace {

struct BatchBuffers {
  float* d_inputs = nullptr;
  float* d_targets = nullptr;
  MseLoss loss;
  float* d_losses = nullptr;
};

void PrepareBuffers(BatchBuffers& buffers, std::size_t count,
                    int batch_capacity, std::size_t max_steps, bool training) {
  CheckCuda(cudaMalloc(&buffers.d_inputs, count * sizeof(float)),
            "allocate inputs");
  if (training) {
    const std::size_t batch_bytes = batch_capacity * sizeof(float);
    CheckCuda(cudaMalloc(&buffers.d_targets, count * sizeof(float)),
              "allocate targets");
    CheckCuda(cudaMalloc(&buffers.loss.d_squared_errors, batch_bytes),
              "allocate squared errors");
    CheckCuda(cudaMalloc(&buffers.loss.d_prediction_gradients, batch_bytes),
              "allocate prediction gradients");
    CheckCuda(cudaMalloc(&buffers.d_losses, max_steps * sizeof(float)),
              "allocate batch losses");
  }
}

void ReleaseBuffers(const BatchBuffers& buffers) {
  if (buffers.d_inputs == nullptr) {
    return;
  }

  cudaFree(buffers.d_losses);
  cudaFree(buffers.loss.d_prediction_gradients);
  cudaFree(buffers.loss.d_squared_errors);
  cudaFree(buffers.d_targets);
  cudaFree(buffers.d_inputs);
}

void RunOnce(Mlp& model, const BatchBuffers& buffers, std::size_t offset,
             float* d_mse, int batch_size, int block_size) {
  const float* d_inputs = buffers.d_inputs + offset;
  const float* d_targets = buffers.d_targets + offset;

  PushRange("forward");
  const float* d_predictions = model.Forward(d_inputs, batch_size);
  PopRange();

  PushRange("MSE forward and reduce");
  buffers.loss.Forward(d_predictions, d_targets, d_mse, batch_size, block_size,
                       model.stream);
  PopRange();

  PushRange("MSE backward");
  const float* d_prediction_gradients = buffers.loss.Backward(
      d_predictions, d_targets, batch_size, block_size, model.stream);
  PopRange();

  PushRange("backward");
  model.Backward(d_inputs, d_prediction_gradients, batch_size);
  PopRange();

  PushRange("SGD");
  SgdStep(model, default_learning_rate, LAB4_SPLIT_SGD);
  PopRange();
}

void UploadEpoch(const Mlp& model, const BatchBuffers& buffers,
                 const TrainingData& data,
                 const std::vector<std::size_t>& order,
                 TrainingData& shuffled) {
  const std::size_t count = order.size();
  for (std::size_t idx = 0; idx < count; ++idx) {
    shuffled.h_inputs[idx] = data.h_inputs[order[idx]];
    shuffled.h_targets[idx] = data.h_targets[order[idx]];
  }

  const std::size_t bytes = count * sizeof(float);
  CheckCuda(cudaMemcpyAsync(buffers.d_inputs, shuffled.h_inputs.data(), bytes,
                            cudaMemcpyHostToDevice, model.stream),
            "upload inputs");
  CheckCuda(cudaMemcpyAsync(buffers.d_targets, shuffled.h_targets.data(), bytes,
                            cudaMemcpyHostToDevice, model.stream),
            "upload targets");
}

void PrintEpochLoss(const BatchBuffers& buffers, std::size_t count,
                    const Experiment& experiment) {
  const std::size_t steps = (count - 1) / experiment.batch_size + 1;
  std::vector<float> h_losses(steps);
  CheckCuda(cudaMemcpy(h_losses.data(), buffers.d_losses, steps * sizeof(float),
                       cudaMemcpyDeviceToHost),
            "download losses");

  double sum = 0.0;
  for (std::size_t step = 0; step < steps; ++step) {
    const std::size_t remaining = count - step * experiment.batch_size;
    sum += static_cast<double>(h_losses[step]) *
           std::min<std::size_t>(experiment.batch_size, remaining);
  }
  std::cout << "updates=" << steps * experiment.epochs
            << " last_epoch_batch_mse=" << sum / count << '\n';
}

void TrainEpoch(Mlp& model, const BatchBuffers& buffers,
                const TrainingData& data, const Experiment& experiment,
                std::mt19937& random, std::vector<std::size_t>& order,
                TrainingData& shuffled) {
  const std::size_t count = order.size();
  const std::size_t steps = (count - 1) / experiment.batch_size + 1;
  PushRange("shuffle and upload");
  std::shuffle(order.begin(), order.end(), random);
  UploadEpoch(model, buffers, data, order, shuffled);
  PopRange();

  for (std::size_t step = 0; step < steps; ++step) {
    const std::size_t offset = step * experiment.batch_size;
    const int batch_size = static_cast<int>(
        std::min<std::size_t>(experiment.batch_size, count - offset));
    RunOnce(model, buffers, offset, buffers.d_losses + step, batch_size,
            experiment.block_size);
  }
  // Перед перезаписью CPU-массивов ждём завершения их передачи.
  CheckCuda(cudaStreamSynchronize(model.stream), "wait for epoch");
}

RunTimes Train(Mlp& model, const BatchBuffers& buffers,
               const TrainingData& data, const Experiment& experiment,
               bool print_loss) {
  using Clock = std::chrono::steady_clock;
  const std::size_t count = data.h_inputs.size();
  const std::size_t steps = (count - 1) / experiment.batch_size + 1;
  const auto h_weights = InitializeParameters(default_seed);
  std::vector<std::size_t> order(count);
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::mt19937 random(default_seed);
  TrainingData shuffled{std::vector<float>(count), std::vector<float>(count)};

  CheckCuda(cudaMemcpyAsync(model.d_parameters, h_weights.data(),
                            h_weights.size() * sizeof(float),
                            cudaMemcpyHostToDevice, model.stream),
            "upload initial parameters");
  CheckCuda(cudaStreamSynchronize(model.stream), "wait for initial parameters");

  const int warmup_epochs = experiment.epochs > 1 ? 1 : 0;
  auto start = Clock::now();
  for (int epoch = 0; epoch < experiment.epochs; ++epoch) {
    if (epoch == warmup_epochs) {
      start = Clock::now();
      PushRange("timed training");
    }

    TrainEpoch(model, buffers, data, experiment, random, order, shuffled);
  }
  const auto end = Clock::now();
  PopRange();

  if (print_loss) {
    PrintEpochLoss(buffers, count, experiment);
  }
  return {std::chrono::duration<double, std::milli>(end - start).count(),
          steps * (experiment.epochs - warmup_epochs)};
}

std::vector<float> Evaluate(Mlp& model, const BatchBuffers& buffers,
                            const std::vector<float>& h_inputs,
                            const std::vector<float>& weights, int capacity) {
  CheckCuda(cudaMemcpyAsync(model.d_parameters, weights.data(),
                            weights.size() * sizeof(float),
                            cudaMemcpyHostToDevice, model.stream),
            "upload checkpoint");
  CheckCuda(cudaMemcpyAsync(buffers.d_inputs, h_inputs.data(),
                            h_inputs.size() * sizeof(float),
                            cudaMemcpyHostToDevice, model.stream),
            "upload eval inputs");

  std::vector<float> h_predictions(h_inputs.size());
  for (std::size_t offset = 0; offset < h_inputs.size(); offset += capacity) {
    const int batch_size = static_cast<int>(
        std::min<std::size_t>(capacity, h_inputs.size() - offset));
    const float* d_predictions =
        model.Forward(buffers.d_inputs + offset, batch_size);
    CheckCuda(cudaMemcpyAsync(h_predictions.data() + offset, d_predictions,
                              batch_size * sizeof(float),
                              cudaMemcpyDeviceToHost, model.stream),
              "download predictions");
  }
  CheckCuda(cudaStreamSynchronize(model.stream), "wait for evaluation");
  return h_predictions;
}

void EvaluateFile(const Options& options, Mlp& model, BatchBuffers& buffers) {
  const auto h_inputs = ReadEvalInputs(options.input);
  const auto checkpoint = options.input.parent_path() / "model.ckpt";
  const auto weights = ReadCheckpoint(checkpoint);
  std::error_code error;
  if (std::filesystem::equivalent(checkpoint, options.output, error)) {
    throw std::invalid_argument("Output would overwrite model.ckpt");
  }

  const int capacity = static_cast<int>(
      std::min<std::size_t>(default_batch_size, h_inputs.size()));
  PrepareModel(model, capacity, false);
  PrepareBuffers(buffers, h_inputs.size(), capacity, 0, false);
  WritePredictions(options.output,
                   Evaluate(model, buffers, h_inputs, weights, capacity));
}

void PrepareTraining(Mlp& model, BatchBuffers& buffers, std::size_t count,
                     int batch_size,
                     const std::vector<Experiment>& experiments) {
  int max_batch_size = batch_size;
  int min_batch_size = batch_size;
  for (const Experiment& experiment : experiments) {
    max_batch_size = std::max(max_batch_size, experiment.batch_size);
    min_batch_size = std::min(min_batch_size, experiment.batch_size);
  }

  const int capacity =
      static_cast<int>(std::min<std::size_t>(count, max_batch_size));
  PrepareModel(model, capacity, true);
  PrepareBuffers(buffers, count, capacity, (count - 1) / min_batch_size + 1,
                 true);
}

void SaveModel(const Mlp& model, const std::filesystem::path& path) {
  std::vector<float> h_weights(parameter_count);
  CheckCuda(
      cudaMemcpy(h_weights.data(), model.d_parameters,
                 h_weights.size() * sizeof(float), cudaMemcpyDeviceToHost),
      "download parameters");
  WriteCheckpoint(path, h_weights);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    PrintHelp();
    return 0;
  }

  Mlp model;
  BatchBuffers buffers;
  int exit_code = 0;
  try {
    const Options options = ParseOptions(argc, argv);
    if (options.training) {
      const TrainingData data = ReadTrainingData(options.input);
      const auto experiments = ReadExperiments(options.experiments);
      const Experiment ordinary{options.batch_size, options.epochs,
                                default_block_size, 0, 1};
      PrepareTraining(model, buffers, data.h_inputs.size(), ordinary.batch_size,
                      experiments);
      Train(model, buffers, data, ordinary, true);
      SaveModel(model, options.output);

      for (const Experiment& experiment : experiments) {
        for (int warmup = 0; warmup < experiment.warmups; ++warmup) {
          Train(model, buffers, data, experiment, false);
        }
        std::vector<RunTimes> samples;
        for (int repeat = 0; repeat < experiment.repeats; ++repeat) {
          samples.push_back(Train(model, buffers, data, experiment, false));
        }
        PrintStatistics(experiment, samples);
      }
    } else {
      EvaluateFile(options, model, buffers);
    }
  } catch (const std::invalid_argument& error) {
    std::cerr << error.what() << '\n';
    exit_code = 2;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    exit_code = 1;
  }

  ReleaseModel(model);
  ReleaseBuffers(buffers);
  return exit_code;
}
