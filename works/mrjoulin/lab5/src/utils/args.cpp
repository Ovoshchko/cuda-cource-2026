/**
 * @file args.cpp
 * @brief Command lines of submission and bench.
 */

#include "utils/args.h"

// Standard library and the remaining project headers.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sstream>

#include "utils/errors.h"

namespace lab5 {
namespace {

constexpr long max_batch = 4096;
constexpr long max_epochs = 100000;

long ParseInteger(const std::string& flag, const std::string& text, long min,
                  long max) {
  char* end = nullptr;
  const long value = std::strtol(text.c_str(), &end, 10);
  if (text.empty() || *end != '\0' || value < min || value > max) {
    throw InputError("bad value '" + text + "' for " + flag + " (use " +
                     std::to_string(min) + ".." + std::to_string(max) + ")");
  }
  return value;
}

// A finite number in [min, max).
float ParseReal(const std::string& flag, const std::string& text, float min,
                float max) {
  char* end = nullptr;
  const float value = std::strtof(text.c_str(), &end);
  if (text.empty() || *end != '\0' || !std::isfinite(value) || value < min ||
      value >= max) {
    throw InputError("bad value '" + text + "' for " + flag);
  }
  return value;
}

Mode ParseMode(const std::string& name) {
  if (name == "train") {
    return Mode::Train;
  }
  if (name == "eval") {
    return Mode::Eval;
  }
  throw InputError("unknown mode '" + name + "' (use train or eval)");
}

ConvAlgo ParseAlgo(const std::string& name) {
  if (name == "fixed") {
    return ConvAlgo::Fixed;
  }
  if (name == "auto") {
    return ConvAlgo::Auto;
  }
  throw InputError("unknown algo '" + name + "' (use fixed or auto)");
}

bool ParseSwitch(const std::string& flag, const std::string& value) {
  if (value == "on") {
    return true;
  }
  if (value == "off") {
    return false;
  }
  throw InputError("bad value '" + value + "' for " + flag + " (use on/off)");
}

// Training flags. Returns false for a flag it does not know.
bool ParseTrainFlag(const std::string& flag, const std::string& value,
                    TrainConfig& train) {
  if (flag == "--epochs") {
    train.epochs = static_cast<int>(ParseInteger(flag, value, 1, max_epochs));
  } else if (flag == "--batch") {
    train.batch = static_cast<int>(ParseInteger(flag, value, 1, max_batch));
  } else if (flag == "--lr") {
    train.lr = ParseReal(flag, value, 1e-8f, 10.0f);
  } else if (flag == "--momentum") {
    train.sgd.momentum = ParseReal(flag, value, 0.0f, 1.0f);
  } else if (flag == "--wd") {
    train.sgd.weight_decay = ParseReal(flag, value, 0.0f, 1.0f);
  } else if (flag == "--seed") {
    train.seed =
        static_cast<std::uint32_t>(ParseInteger(flag, value, 0, 4294967295L));
  } else if (flag == "--augment") {
    train.augment = ParseSwitch(flag, value);
  } else if (flag == "--algo") {
    train.algo = ParseAlgo(value);
  } else if (flag == "--time-limit") {
    train.time_limit = ParseReal(flag, value, 0.0f, 1e7f);
  } else {
    return false;
  }
  return true;
}

template <typename T, typename Parse>
std::vector<T> ParseList(const std::string& text, Parse parse) {
  std::vector<T> values;
  std::stringstream stream(text);
  std::string item;
  while (std::getline(stream, item, ',')) {
    values.push_back(parse(item));
  }
  return values;
}

}  // namespace

void PrintUsage(const char* program) {
  std::printf(
      "Usage: %s --mode train --input <train.bin> --output <model.ckpt>\n"
      "          [--val <val.bin>] [training options]\n"
      "       %s [--mode eval] --input <test.bin> --output <pred.txt>\n"
      "          [--errors <errors.txt>]\n"
      "       %s --help\n"
      "\n"
      "AlexNet-style CNN for CIFAR-100: 5 conv + 3 linear layers, LayerNorm\n"
      "after the first linear layer, softmax cross-entropy, SGD momentum.\n"
      "\n"
      "Input files: CIFAR-100 binary format, 3074-byte records (coarse\n"
      "label 0-19, fine label 0-99, 1024 bytes each of R, G, B).\n"
      "\n"
      "Modes:\n"
      "  train  trains from scratch on the fine labels and writes a\n"
      "         binary checkpoint (18.8 MB) to --output\n"
      "  eval   default. Loads %s from the directory of --input and\n"
      "         writes one predicted class (0-99) per line to --output;\n"
      "         logs loss and accuracy against the labels of the file;\n"
      "         --errors writes the indices of misclassified images\n"
      "\n"
      "Training options (defaults):\n"
      "  --val <file>      validation set, evaluated after every epoch\n"
      "  --epochs N        epochs (enough for %d updates)\n"
      "  --batch N         mini-batch size (%d); the last batch of an\n"
      "                    epoch takes the remaining samples\n"
      "  --lr X            peak learning rate (%g), 5%% linear warm-up,\n"
      "                    then cosine decay to 0\n"
      "  --momentum X      SGD momentum (0.9)\n"
      "  --wd X            weight decay (5e-4)\n"
      "  --seed N          weights, shuffling and augmentation (%u)\n"
      "  --augment on|off  random flip and shift by up to 4 px (off)\n"
      "  --algo fixed|auto cuDNN algorithms: fixed implicit GEMM or\n"
      "                    heuristics (auto)\n"
      "  --time-limit S    stop after the epoch that crosses S seconds\n"
      "                    (%g, 0 = none)\n"
      "\n"
      "Exit codes: 0 success, 1 runtime error or --output naming an input\n"
      "or the checkpoint, 2 bad arguments or input (also a missing or\n"
      "broken checkpoint).\n",
      program, program, program, checkpoint_name, default_updates,
      default_batch, static_cast<double>(default_lr), default_seed,
      default_time_limit);
}

Options ParseArgs(const std::vector<std::string>& args) {
  Options options;
  for (std::size_t i = 0; i < args.size(); i += 2) {
    const std::string& flag = args[i];
    if (i + 1 >= args.size()) {
      throw InputError("missing value for " + flag);
    }
    const std::string& value = args[i + 1];
    if (flag == "--input") {
      options.input_path = value;
    } else if (flag == "--output") {
      options.output_path = value;
    } else if (flag == "--mode") {
      options.mode = ParseMode(value);
    } else if (flag == "--val") {
      options.val_path = value;
    } else if (flag == "--errors") {
      options.errors_path = value;
    } else if (!ParseTrainFlag(flag, value, options.train)) {
      throw InputError("unknown argument '" + flag + "'");
    }
  }
  if (options.input_path.empty() || options.output_path.empty()) {
    throw InputError("--input and --output are required");
  }
  return options;
}

BenchOptions ParseBenchArgs(const std::vector<std::string>& args) {
  BenchOptions options;
  for (std::size_t i = 0; i + 1 < args.size(); i += 2) {
    const std::string& value = args[i + 1];
    if (args[i] == "--data") {
      options.data_path = value;
    } else if (args[i] == "--batches") {
      options.batches = ParseList<int>(
          value, [](const std::string& s) { return std::stoi(s); });
    } else if (args[i] == "--algos") {
      options.algos = ParseList<ConvAlgo>(value, ParseAlgo);
    } else if (args[i] == "--steps") {
      options.steps = std::stoi(value);
    } else {
      throw InputError("unknown argument '" + args[i] + "'");
    }
  }
  return options;
}

}  // namespace lab5
