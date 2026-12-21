#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string_view>

#include "utils.h"

#ifdef LAB4_NVTX
#include <nvtx3/nvToolsExt.h>
#endif

#include "model.h"

namespace {

constexpr const char* checkpoint_version = "lab4-mlp-1";
constexpr std::uintmax_t max_checkpoint_bytes = 1024 * 1024;

std::string_view ReadOptionValue(int argc, char** argv, int idx) {
  if (idx + 1 == argc || std::string_view(argv[idx + 1]).empty() ||
      std::string_view(argv[idx + 1]).substr(0, 2) == "--") {
    throw std::invalid_argument("Missing value for " + std::string(argv[idx]));
  }
  return argv[idx + 1];
}

bool ParseTrainingMode(std::string_view value) {
  if (value != "train" && value != "eval") {
    throw std::invalid_argument("Mode must be train or eval");
  }
  return value == "train";
}

int ParsePositive(std::string_view value, int maximum) {
  int parsed = 0;
  const auto result =
      std::from_chars(value.data(), value.data() + value.size(), parsed);
  if (result.ec != std::errc{} || result.ptr != value.data() + value.size() ||
      parsed <= 0 || parsed > maximum) {
    throw std::invalid_argument("Invalid positive integer: " +
                                std::string(value));
  }
  return parsed;
}

std::ifstream OpenInput(const std::filesystem::path& path) {
  std::ifstream input(path);
  if (!input) {
    throw std::invalid_argument("Cannot read " + path.string());
  }
  input.imbue(std::locale::classic());
  return input;
}

std::string_view NextField(std::string_view& row) {
  constexpr std::string_view whitespace = " \t\r\n\v\f";
  const std::size_t first = row.find_first_not_of(whitespace);
  if (first == std::string_view::npos) {
    return {};
  }

  row.remove_prefix(first);
  const auto field = row.substr(0, row.find_first_of(whitespace));
  row.remove_prefix(field.size());
  return field;
}

bool ReadFloatField(std::string_view field, float& value) {
  std::istringstream input{std::string(field)};
  input.imbue(std::locale::classic());
  return (input >> value) && input.eof() && std::isfinite(value);
}

bool ReadIntField(std::string_view field, int& value) {
  std::istringstream input{std::string(field)};
  input.imbue(std::locale::classic());
  return (input >> value) && input.eof();
}

std::string RowLocation(const std::filesystem::path& path,
                        std::size_t line_number) {
  return path.string() + ":" + std::to_string(line_number);
}

TrainingData ReadPoints(const std::filesystem::path& path, bool has_targets) {
  auto input = OpenInput(path);
  TrainingData points;
  std::string line;
  std::size_t line_number = 0;
  while (std::getline(input, line)) {
    ++line_number;
    std::string_view row(line);
    const auto x_field = NextField(row);
    if (x_field.empty()) {
      continue;
    }

    float x = 0.0f;
    float y = 0.0f;
    if (!ReadFloatField(x_field, x) ||
        (has_targets && !ReadFloatField(NextField(row), y)) ||
        !NextField(row).empty()) {
      throw std::invalid_argument("Invalid input row: " +
                                  RowLocation(path, line_number));
    }

    points.h_inputs.push_back(x);
    if (has_targets) {
      points.h_targets.push_back(y);
    }
  }
  if (input.bad() || !input.eof() || points.h_inputs.empty()) {
    throw std::invalid_argument("Empty or unreadable input: " + path.string());
  }
  return points;
}

void WriteValues(const std::filesystem::path& path,
                 const std::vector<float>& values, const char* header) {
  for (const float value : values) {
    if (!std::isfinite(value)) {
      throw std::runtime_error("Result contains a nonfinite value");
    }
  }
  std::ofstream output(path);
  output.imbue(std::locale::classic());
  if (header != nullptr) {
    output << header << '\n';
  }
  output << std::setprecision(std::numeric_limits<float>::max_digits10);
  for (const float value : values) {
    output << value << '\n';
  }
  output.close();
  if (!output) {
    throw std::runtime_error("Cannot write " + path.string());
  }
}

}  // namespace

void PushRange(const char* name) {
#ifdef LAB4_NVTX
  nvtxRangePushA(name);
#else
  (void)name;
#endif
}

void PopRange() {
#ifdef LAB4_NVTX
  nvtxRangePop();
#endif
}

void PrintHelp() {
  std::cout
      << "Usage: submission --input FILE --output FILE [--mode train|eval]\n"
         "  train: read x y pairs and save weights to --output.\n"
         "  eval (default): read x, load model.ckpt beside --input,\n"
         "                  and write one prediction per line.\n"
         "Train options: --epochs N (100), --batch-size N (32),\n"
         "               --experiments FILE (batch epochs block warmups "
         "repeats).\n"
         "Use --help to show this message.\n";
}

Options ParseOptions(int argc, char** argv) {
  Options options;
  bool has_mode = false;
  bool has_epochs = false;
  bool has_batch_size = false;
  for (int idx = 1; idx < argc; idx += 2) {
    const std::string_view flag(argv[idx]);
    const auto value = ReadOptionValue(argc, argv, idx);
    if (flag == "--input" && options.input.empty()) {
      options.input = value;
    } else if (flag == "--output" && options.output.empty()) {
      options.output = value;
    } else if (flag == "--experiments" && options.experiments.empty()) {
      options.experiments = value;
    } else if (flag == "--mode" && !has_mode) {
      options.training = ParseTrainingMode(value);
      has_mode = true;
    } else if (flag == "--epochs" && !has_epochs) {
      options.epochs = ParsePositive(value, std::numeric_limits<int>::max());
      has_epochs = true;
    } else if (flag == "--batch-size" && !has_batch_size) {
      options.batch_size = ParsePositive(value, max_supported_batch_size);
      has_batch_size = true;
    } else {
      throw std::invalid_argument("Unknown or repeated option: " +
                                  std::string(flag));
    }
  }

  if (options.input.empty() || options.output.empty()) {
    throw std::invalid_argument("--input and --output are required");
  }
  if (!options.training &&
      (has_epochs || has_batch_size || !options.experiments.empty())) {
    throw std::invalid_argument("Training options require --mode train");
  }
  return options;
}

TrainingData ReadTrainingData(const std::filesystem::path& path) {
  return ReadPoints(path, true);
}

std::vector<float> ReadEvalInputs(const std::filesystem::path& path) {
  return ReadPoints(path, false).h_inputs;
}

std::vector<float> ReadCheckpoint(const std::filesystem::path& path) {
  std::error_code error;
  const auto bytes = std::filesystem::file_size(path, error);
  if (error || bytes == 0 || bytes > max_checkpoint_bytes) {
    throw std::invalid_argument("Invalid checkpoint: " + path.string());
  }

  auto input = OpenInput(path);
  std::string version;
  if (!(input >> version) || version != checkpoint_version) {
    throw std::invalid_argument("Invalid checkpoint version");
  }
  std::vector<float> weights(parameter_count);
  for (float& weight : weights) {
    if (!(input >> weight) || !std::isfinite(weight)) {
      throw std::invalid_argument("Invalid checkpoint weights");
    }
  }
  if (!(input >> std::ws).eof() || input.bad()) {
    throw std::invalid_argument("Invalid checkpoint contents");
  }
  return weights;
}

void WriteCheckpoint(const std::filesystem::path& path,
                     const std::vector<float>& weights) {
  WriteValues(path, weights, checkpoint_version);
}

void WritePredictions(const std::filesystem::path& path,
                      const std::vector<float>& predictions) {
  WriteValues(path, predictions, nullptr);
}

std::vector<Experiment> ReadExperiments(const std::filesystem::path& path) {
  if (path.empty()) {
    return {};
  }

  auto input = OpenInput(path);
  std::vector<Experiment> experiments;
  std::string line;
  std::size_t line_number = 0;
  while (std::getline(input, line)) {
    ++line_number;
    std::string_view row(line);
    const auto batch_field = NextField(row);
    if (batch_field.empty() || batch_field.front() == '#') {
      continue;
    }

    Experiment experiment{};
    if (!ReadIntField(batch_field, experiment.batch_size) ||
        !ReadIntField(NextField(row), experiment.epochs) ||
        !ReadIntField(NextField(row), experiment.block_size) ||
        !ReadIntField(NextField(row), experiment.warmups) ||
        !ReadIntField(NextField(row), experiment.repeats) ||
        !NextField(row).empty()) {
      throw std::invalid_argument("Invalid experiments row: " +
                                  RowLocation(path, line_number));
    }

    if (experiment.batch_size <= 0 ||
        experiment.batch_size > max_supported_batch_size ||
        experiment.epochs <= 0 || experiment.block_size <= 0 ||
        experiment.block_size > 1024 ||
        (experiment.block_size & (experiment.block_size - 1)) != 0 ||
        experiment.warmups < 0 || experiment.repeats <= 0) {
      throw std::invalid_argument("Invalid experiment settings: " +
                                  RowLocation(path, line_number));
    }
    experiments.push_back(experiment);
  }
  if (input.bad() || !input.eof() || experiments.empty()) {
    throw std::invalid_argument("Empty or unreadable experiments file: " +
                                path.string());
  }
  return experiments;
}

void PrintStatistics(const Experiment& experiment,
                     const std::vector<RunTimes>& samples) {
  std::vector<double> times;
  for (const RunTimes& sample : samples) {
    times.push_back(sample.training_ms);
  }
  std::sort(times.begin(), times.end());
  const double median =
      (times[times.size() / 2] + times[(times.size() - 1) / 2]) / 2.0;
  const std::size_t updates = samples.front().updates;
  std::cout << "batch=" << experiment.batch_size
            << " block=" << experiment.block_size
            << " epochs=" << experiment.epochs << " repeats=" << samples.size()
            << " updates=" << updates << " median_ms=" << median
            << " step_us=" << median * 1000 / updates << '\n';
}

void CheckCuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

void CheckCublas(cublasStatus_t status, const char* operation) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(operation) + ": cuBLAS status " +
                             std::to_string(status));
  }
}

void CheckCudnn(cudnnStatus_t status, const char* operation) {
  if (status != CUDNN_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudnnGetErrorString(status));
  }
}
