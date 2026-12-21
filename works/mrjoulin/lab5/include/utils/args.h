/**
 * @file args.h
 * @brief Command lines of submission and bench.
 */

#ifndef LAB5_UTILS_ARGS_H
#define LAB5_UTILS_ARGS_H

#include <string>
#include <vector>

#include "kernels/conv.h"
#include "modes/train.h"

namespace lab5 {

/** eval looks for this file in the directory of --input. */
inline constexpr const char* checkpoint_name = "model.ckpt";

enum class Mode { Train, Eval };

/** Arguments of submission. */
struct Options {
  Mode mode = Mode::Eval;
  std::string input_path;
  std::string output_path;
  std::string val_path;     // train: optional validation set for the log
  std::string errors_path;  // eval: optional file for the list of errors
  TrainConfig train;
};

/** Arguments of bench. */
struct BenchOptions {
  std::string data_path;  // CIFAR file; random images when empty
  std::vector<int> batches = {32, 64, 128, 256};
  std::vector<ConvAlgo> algos = {ConvAlgo::Fixed, ConvAlgo::Auto};
  int steps = 30;
};

/** --help text of submission. */
void PrintUsage(const char* program);

/** Flag-value pairs of submission. Throws InputError. */
Options ParseArgs(const std::vector<std::string>& args);

/** Flag-value pairs of bench. Throws InputError or std::invalid_argument. */
BenchOptions ParseBenchArgs(const std::vector<std::string>& args);

}  // namespace lab5

#endif  // LAB5_UTILS_ARGS_H
