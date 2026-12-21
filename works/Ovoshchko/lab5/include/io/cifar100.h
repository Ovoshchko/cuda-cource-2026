#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

#include "config/cifar100_constants.h"

namespace lab5 {

struct CifarSample {
  std::array<std::uint8_t, image_elements_constant> pixels;
  int label;
};

struct ImageTransform {
  int dx = 0;
  int dy = 0;
  bool flip = false;
};

ImageTransform MakeTransform(std::uint32_t seed, std::size_t epoch,
                             std::size_t index);

struct Batch {
  std::vector<float> images;
  std::vector<int> labels;
};

struct DatasetSplit {
  std::vector<std::size_t> train;
  std::vector<std::size_t> validation;
};

std::vector<CifarSample> ReadCifar100(const std::filesystem::path &path);
DatasetSplit SplitTrainingData(std::size_t sample_count,
                               std::size_t validation_count,
                               std::uint32_t seed);

// Indices are positions in the original file. Images are FP32 NCHW in [0, 1].
Batch PrepareBatch(const std::vector<CifarSample> &samples,
                   const std::size_t *indices, std::size_t count);
void PrepareBatch(const std::vector<CifarSample> &samples,
                  const std::size_t *indices, std::size_t count, float *images,
                  int *labels);

void PrepareNormalizedBatch(const std::vector<CifarSample> &samples,
                            const std::size_t *indices, std::size_t count,
                            float *images, int *labels, std::uint32_t seed,
                            std::size_t epoch);

}  // namespace lab5
