#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

inline constexpr int default_epochs = 100;
inline constexpr int default_batch_size = 32;
inline constexpr int default_block_size = 64;
inline constexpr float default_learning_rate = 0.05f;
inline constexpr std::uint32_t default_seed = 42;
inline constexpr int max_supported_batch_size = (1 << 27) / 16;

struct Options {
  std::filesystem::path input;
  std::filesystem::path output;
  std::filesystem::path experiments;
  bool training = false;
  int epochs = default_epochs;
  int batch_size = default_batch_size;
};

struct TrainingData {
  std::vector<float> h_inputs;
  std::vector<float> h_targets;
};

struct Experiment {
  int batch_size;
  int epochs;
  int block_size;
  int warmups;
  int repeats;
};

struct RunTimes {
  double training_ms;
  std::size_t updates;
};

void PrintHelp();
void PushRange(const char* name);
void PopRange();
Options ParseOptions(int argc, char** argv);
TrainingData ReadTrainingData(const std::filesystem::path& path);
std::vector<float> ReadEvalInputs(const std::filesystem::path& path);
std::vector<float> ReadCheckpoint(const std::filesystem::path& path);
void WriteCheckpoint(const std::filesystem::path& path,
                     const std::vector<float>& weights);
void WritePredictions(const std::filesystem::path& path,
                      const std::vector<float>& predictions);
std::vector<Experiment> ReadExperiments(const std::filesystem::path& path);
void PrintStatistics(const Experiment& experiment,
                     const std::vector<RunTimes>& samples);
void CheckCuda(cudaError_t status, const char* operation);
void CheckCublas(cublasStatus_t status, const char* operation);
void CheckCudnn(cudnnStatus_t status, const char* operation);
