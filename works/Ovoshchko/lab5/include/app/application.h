#pragma once

#include <cstddef>
#include <filesystem>
#include <vector>

#include "config/training.h"
#include "io/cifar100.h"

namespace lab5 {

void RunTraining(const std::vector<CifarSample> &samples,
                 const std::filesystem::path &checkpoint,
                 const TrainingOptions &options);
void RunEvaluation(const std::vector<CifarSample> &samples,
                   const std::vector<float> &parameters,
                   const std::filesystem::path &output,
                   const std::filesystem::path &errors_output,
                   std::size_t batch_size, HostStaging staging, bool normalized,
                   bool gpu_preprocess);

}  // namespace lab5
