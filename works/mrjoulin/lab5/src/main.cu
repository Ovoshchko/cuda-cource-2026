/**
 * @file main.cu
 * @brief Lab 5 submission: AlexNet-style CNN on CIFAR-100.
 *
 * train: reads a CIFAR-100 binary file, trains from scratch and writes a
 * checkpoint. eval (default): loads model.ckpt from the directory of the
 * input file and writes one predicted class per line. Logs go to stdout,
 * errors to stderr. Exit codes: 0 success, 1 runtime error, 2 bad arguments
 * or input.
 */

#include "utils/args.h"

// Standard library and the remaining project headers.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "modes/eval.h"
#include "modes/train.h"
#include "utils/data_io.h"
#include "utils/errors.h"
#include "utils/run_helpers.h"

namespace lab5 {
namespace {

constexpr int exit_bad_input = 2;
constexpr double ms_per_s = 1000.0;
constexpr int log_lines = 30;

// Epochs until the last one or the first that ends past the time limit. At
// most about log_lines epochs are logged, each log line waits for the GPU.
// Without it the host runs at most one epoch ahead: the pageable upload of
// the next epoch waits for the previous one.
void TrainEpochs(Trainer& trainer, const GpuDataset* val_gpu,
                 double time_limit) {
  const Clock::time_point start = Clock::now();
  const int epochs = trainer.Epochs();
  const int log_every = std::max(1, epochs / log_lines);
  for (int epoch = 1; epoch <= epochs; ++epoch) {
    trainer.RunEpoch();
    const bool stop = time_limit > 0.0 &&
                      MsSince(start) / ms_per_s > time_limit && epoch < epochs;
    if (epoch % log_every == 0 || epoch == epochs || stop) {
      const EpochStats stats = trainer.LastEpoch();
      PrintEpoch(epoch, stats, trainer, val_gpu, MsSince(start) / ms_per_s);
    }
    if (stop) {
      std::printf("time limit %.0f s reached, stopping after epoch %d\n",
                  time_limit, epoch);
      break;
    }
  }
  trainer.Synchronize();
}

int RunTrain(const Options& options) {
  CheckOutputPath(options.output_path, {options.input_path, options.val_path});
  const Dataset train = ReadCifar(options.input_path);
  std::unique_ptr<Dataset> val;
  if (!options.val_path.empty()) {
    val = std::make_unique<Dataset>(ReadCifar(options.val_path));
  }
  Clock::time_point start = Clock::now();
  InitDevice();
  const double init_ms = MsSince(start);

  start = Clock::now();
  Trainer trainer(train, options.train);
  std::unique_ptr<GpuDataset> val_gpu;
  if (val) {
    val_gpu = std::make_unique<GpuDataset>(*val, trainer.Net().Stream());
  }
  trainer.Synchronize();
  const double setup_ms = MsSince(start);
  PrintTrainHeader(trainer, train, val.get(), options.train);
  PrintBaselines(trainer, train, val.get(), val_gpu.get());

  start = Clock::now();
  TrainEpochs(trainer, val_gpu.get(), options.train.time_limit);
  const double train_ms = MsSince(start);
  std::printf("time init_ms=%.1f setup_ms=%.1f train_ms=%.1f\n", init_ms,
              setup_ms, train_ms);
  SaveCheckpoint(options.output_path, trainer.Result());
  std::printf("saved %s\n", options.output_path.c_str());
  return EXIT_SUCCESS;
}

int RunEval(const Options& options) {
  const std::string checkpoint_path =
      (std::filesystem::path(options.input_path).parent_path() /
       checkpoint_name)
          .string();
  CheckOutputPath(options.output_path,
                  {options.input_path, checkpoint_path, options.errors_path});
  if (!options.errors_path.empty()) {
    CheckOutputPath(options.errors_path, {options.input_path, checkpoint_path});
  }
  const Checkpoint checkpoint = LoadCheckpoint(checkpoint_path);
  const Dataset data = ReadCifar(options.input_path);
  const Clock::time_point start = Clock::now();
  InitDevice();
  Cnn cnn(std::min(eval_batch, data.count), ConvAlgo::Auto);
  cnn.SetParams(checkpoint.params);
  const GpuDataset data_gpu(data, cnn.Stream());
  const EvalResult result = Evaluate(cnn, data_gpu, checkpoint.norm);
  WriteInts(options.output_path, result.predictions);
  if (!options.errors_path.empty()) {
    WriteInts(options.errors_path, result.errors);
  }
  std::printf(
      "eval samples=%d loss=%.4f accuracy=%.4f errors=%zu checkpoint=%s "
      "time_ms=%.1f\n",
      data.count, result.loss, result.accuracy, result.errors.size(),
      checkpoint_path.c_str(), MsSince(start));
  return EXIT_SUCCESS;
}

}  // namespace

int Main(int argc, char** argv) {
  const std::vector<std::string> args(argv + 1, argv + argc);
  for (const std::string& arg : args) {
    if (arg == "--help" || arg == "-h") {
      PrintUsage(argv[0]);
      return EXIT_SUCCESS;
    }
  }

  try {
    const Options options = ParseArgs(args);
    return options.mode == Mode::Train ? RunTrain(options) : RunEval(options);
  } catch (const InputError& error) {
    std::fprintf(stderr, "error: %s\nRun with --help for usage.\n",
                 error.what());
    return exit_bad_input;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "runtime error: %s\n", error.what());
    return EXIT_FAILURE;
  }
}

}  // namespace lab5

int main(int argc, char** argv) { return lab5::Main(argc, argv); }
