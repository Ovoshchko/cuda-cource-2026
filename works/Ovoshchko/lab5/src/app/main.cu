#include <charconv>
#include <cmath>
#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

#include "app/application.h"
#include "io/checkpoint.h"
#include "io/cifar100.h"
#include "io/output.h"

namespace {

enum class Mode { kTrain, kEval };

struct Options {
  std::filesystem::path input;
  std::filesystem::path output;
  std::filesystem::path errors_output;
  Mode mode = Mode::kEval;
  lab5::TrainingOptions training;
  bool train_only_options = false;
};

Mode ParseMode(std::string_view value) {
  if (value == "train") {
    return Mode::kTrain;
  }
  if (value == "eval") {
    return Mode::kEval;
  }
  throw std::invalid_argument("Unknown mode: " + std::string(value));
}

lab5::HostStaging ParseStaging(std::string_view value) {
  if (value == "pinned") {
    return lab5::HostStaging::kPinned;
  }
  if (value == "pageable") {
    return lab5::HostStaging::kPageable;
  }
  throw std::invalid_argument("--staging expects pinned or pageable");
}

template <typename T>
T ParseInteger(std::string_view flag, std::string_view value) {
  T number = 0;
  const auto end = value.data() + value.size();
  const auto parsed = std::from_chars(value.data(), end, number);
  if (parsed.ec != std::errc{} || parsed.ptr != end) {
    throw std::invalid_argument("Invalid integer for " + std::string(flag));
  }
  return number;
}

float ParseRate(const std::string &value, std::string_view flag) {
  std::size_t parsed = 0;
  float rate = 0.0f;
  try {
    rate = std::stof(value, &parsed);
  } catch (const std::out_of_range &) {
    throw std::invalid_argument(std::string(flag) + " is out of range");
  }
  if (parsed != value.size() || !std::isfinite(rate) || rate < 0.0f ||
      (rate == 0.0f && flag != "--momentum" && flag != "--weight-decay") ||
      (flag == "--momentum" && rate >= 1.0f)) {
    throw std::invalid_argument("Invalid value for " + std::string(flag));
  }
  return rate;
}

void ParseTrainingOption(std::string_view flag, const std::string &value,
                         Options &options) {
  if (flag == "--epochs") {
    options.training.epochs = ParseInteger<std::size_t>(flag, value);
  } else if (flag == "--seed") {
    options.training.seed = ParseInteger<std::uint32_t>(flag, value);
  } else if (flag == "--learning-rate") {
    options.training.learning_rate = ParseRate(value, flag);
  } else if (flag == "--momentum") {
    options.training.momentum = ParseRate(value, flag);
  } else if (flag == "--weight-decay") {
    options.training.weight_decay = ParseRate(value, flag);
  } else if (flag == "--cosine-min-lr") {
    options.training.cosine_min_lr = ParseRate(value, flag);
  } else if (flag == "--lr-drop-after") {
    options.training.lr_drop_after = ParseInteger<std::size_t>(flag, value);
  } else if (flag == "--lr-after-drop") {
    options.training.lr_after_drop = ParseRate(value, flag);
  } else if (flag == "--validation-count") {
    options.training.validation_count = ParseInteger<std::size_t>(flag, value);
  } else {
    throw std::invalid_argument("Unknown option: " + std::string(flag));
  }
  options.train_only_options = true;
}

void ValidateOptions(const Options &options) {
  if (options.input.empty() || options.output.empty()) {
    throw std::invalid_argument("--input and --output are required");
  }
  if (options.training.epochs == 0 || options.training.batch_size == 0) {
    throw std::invalid_argument("--epochs and --batch-size must be positive");
  }
  if (options.training.prefetch &&
      options.training.staging != lab5::HostStaging::kPinned) {
    throw std::invalid_argument("--prefetch requires pinned staging");
  }
  const auto drop_after = options.training.lr_drop_after;
  const auto minimum = options.training.cosine_min_lr;
  if (minimum && (drop_after || options.training.lr_after_drop)) {
    throw std::invalid_argument("Cannot combine cosine and step schedules");
  }
  if (minimum && *minimum > options.training.learning_rate) {
    throw std::invalid_argument("--cosine-min-lr exceeds --learning-rate");
  }
  if (drop_after.has_value() != options.training.lr_after_drop.has_value()) {
    throw std::invalid_argument(
        "--lr-drop-after and --lr-after-drop must be used together");
  }
  if (drop_after &&
      (*drop_after == 0 || *drop_after >= options.training.epochs)) {
    throw std::invalid_argument(
        "--lr-drop-after must be between 1 and epochs - 1");
  }
  if (options.mode == Mode::kEval && options.train_only_options) {
    throw std::invalid_argument("Training options require --mode train");
  }
  if (options.mode == Mode::kTrain && !options.errors_output.empty()) {
    throw std::invalid_argument("--errors-output requires --mode eval");
  }
}

void ParseValueOption(Options &options, std::string_view flag,
                      const char *value) {
  if (flag == "--input") {
    options.input = value;
  } else if (flag == "--output") {
    options.output = value;
  } else if (flag == "--mode") {
    options.mode = ParseMode(value);
  } else if (flag == "--batch-size") {
    options.training.batch_size = ParseInteger<std::size_t>(flag, value);
  } else if (flag == "--staging") {
    options.training.staging = ParseStaging(value);
  } else if (flag == "--errors-output") {
    if (*value == '\0') {
      throw std::invalid_argument("--errors-output requires a path");
    }
    options.errors_output = value;
  } else {
    ParseTrainingOption(flag, value, options);
  }
}

Options ParseOptions(int argc, char **argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string_view flag = argv[i];
    if (flag == "--gpu-preprocess") {
      options.training.gpu_preprocess = true;
      continue;
    }
    if (flag == "--autotune" || flag == "--prefetch" || flag == "--augment") {
      options.training.autotune |= flag == "--autotune";
      options.training.prefetch |= flag == "--prefetch";
      options.training.augment |= flag == "--augment";
      options.train_only_options = true;
      continue;
    }
    if (i + 1 == argc || std::string_view(argv[i + 1]).substr(0, 2) == "--") {
      throw std::invalid_argument("Missing value for " + std::string(flag));
    }
    const char *value = argv[++i];
    ParseValueOption(options, flag, value);
  }
  ValidateOptions(options);
  return options;
}

void PrintHelp() {
  const lab5::TrainingOptions defaults;
  const auto staging =
      defaults.staging == lab5::HostStaging::kPinned ? "pinned" : "pageable";
  std::cout
      << "Usage: submission --input PATH --output PATH [--mode train|eval]\n"
      << "Input: a binary CIFAR-100 file (" << lab5::record_bytes_constant
      << " bytes per record).\n"
      << "Train: write weights to --output. Options: --autotune, --prefetch, "
         "--augment (crop, flip, RGB normalization), --epochs N ("
      << defaults.epochs << "), --seed N (" << defaults.seed
      << "), --learning-rate F (" << defaults.learning_rate
      << "), --momentum F (" << defaults.momentum << "), --weight-decay F ("
      << defaults.weight_decay
      << "), --cosine-min-lr F or --lr-drop-after N --lr-after-drop F, "
         "--validation-count N (1/"
      << lab5::validation_divisor_constant << " of input records).\n"
      << "Eval (default): read model.ckpt next to --input and write one "
         "class per line to --output. Use --errors-output PATH to save "
         "zero-based indices of incorrect predictions.\n"
      << "Both modes support --gpu-preprocess, --batch-size N ("
      << defaults.batch_size << ") and --staging pinned|pageable (" << staging
      << ").\n";
}

void CheckErrorsOutput(const Options &options,
                       const std::filesystem::path &checkpoint) {
  if (options.errors_output.empty()) {
    return;
  }
  lab5::RejectOutputAlias(options.errors_output, options.input);
  lab5::RejectOutputAlias(options.errors_output, checkpoint);
  if (std::filesystem::exists(options.output)) {
    lab5::RejectOutputAlias(options.errors_output, options.output);
  }
  if (std::filesystem::weakly_canonical(options.errors_output) ==
      std::filesystem::weakly_canonical(options.output)) {
    throw std::runtime_error("--errors-output conflicts with --output");
  }
}

void Evaluate(const Options &options,
              const std::vector<lab5::CifarSample> &samples) {
  const auto checkpoint = options.input.parent_path() / "model.ckpt";
  bool normalized = false;
  const auto parameters = lab5::ReadCheckpoint(checkpoint, &normalized);
  lab5::RejectOutputAlias(options.output, checkpoint);
  CheckErrorsOutput(options, checkpoint);
#ifdef LAB5_WITH_CUDA
  lab5::RunEvaluation(samples, parameters, options.output,
                      options.errors_output, options.training.batch_size,
                      options.training.staging, normalized,
                      options.training.gpu_preprocess);
#else
  throw std::runtime_error("Inference requires a CUDA build");
#endif
}

void Run(const Options &options) {
  const auto samples = lab5::ReadCifar100(options.input);
  lab5::RejectOutputAlias(options.output, options.input);

  if (options.mode == Mode::kTrain) {
    if (options.training.validation_count.value_or(0) >= samples.size()) {
      throw std::invalid_argument("The training split must contain samples");
    }
#ifdef LAB5_WITH_CUDA
    lab5::RunTraining(samples, options.output, options.training);
    return;
#else
    throw std::runtime_error("Training requires a CUDA build");
#endif
  }

  Evaluate(options, samples);
}

}  // namespace

int main(int argc, char **argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    PrintHelp();
    return 0;
  }
  try {
    Run(ParseOptions(argc, argv));
    return 0;
  } catch (const std::invalid_argument &error) {
    std::cerr << error.what() << '\n';
    return 2;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
