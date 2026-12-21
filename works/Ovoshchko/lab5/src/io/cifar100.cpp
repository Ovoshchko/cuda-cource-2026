#include "io/cifar100.h"

#include <algorithm>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>

namespace lab5 {

std::vector<CifarSample> ReadCifar100(const std::filesystem::path &path) {
  std::error_code error;
  if (!std::filesystem::is_regular_file(path, error)) {
    throw std::invalid_argument("Expected a CIFAR-100 file: " + path.string());
  }
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  const std::streamoff size = input.tellg();
  if (size <= 0 || size % record_bytes_constant != 0) {
    throw std::invalid_argument("Invalid CIFAR-100 file size: " +
                                path.string());
  }
  input.seekg(0);

  const auto count = static_cast<std::size_t>(size / record_bytes_constant);
  std::vector<CifarSample> samples;
  samples.reserve(count);
  std::array<std::uint8_t, record_bytes_constant> record;
  for (std::size_t i = 0; i < count; ++i) {
    if (!input.read(reinterpret_cast<char *>(record.data()), record.size())) {
      throw std::invalid_argument("Cannot read CIFAR-100 file: " +
                                  path.string());
    }
    if (record[0] >= coarse_class_count_constant ||
        record[1] >= class_count_constant) {
      throw std::invalid_argument("Invalid CIFAR-100 label at record " +
                                  std::to_string(i) + ": " + path.string());
    }
    auto &sample = samples.emplace_back();
    std::copy(record.begin() + label_bytes_constant, record.end(),
              sample.pixels.begin());
    sample.label = record[1];
  }
  return samples;
}

DatasetSplit SplitTrainingData(std::size_t sample_count,
                               std::size_t validation_count,
                               std::uint32_t seed) {
  if (validation_count >= sample_count) {
    throw std::invalid_argument("The training split must contain samples");
  }
  DatasetSplit split;
  split.train.resize(sample_count);
  std::iota(split.train.begin(), split.train.end(), std::size_t{0});
  std::mt19937 random(seed);
  std::shuffle(split.train.begin(), split.train.end(), random);
  const auto validation_begin = split.train.end() - validation_count;
  split.validation.assign(validation_begin, split.train.end());
  split.train.erase(validation_begin, split.train.end());
  return split;
}

Batch PrepareBatch(const std::vector<CifarSample> &samples,
                   const std::size_t *indices, std::size_t count) {
  Batch batch;
  batch.images.resize(count * image_elements_constant);
  batch.labels.resize(count);
  PrepareBatch(samples, indices, count, batch.images.data(),
               batch.labels.data());
  return batch;
}

void PrepareBatch(const std::vector<CifarSample> &samples,
                  const std::size_t *indices, std::size_t count, float *images,
                  int *labels) {
  for (std::size_t row = 0; row < count; ++row) {
    const auto &sample = samples.at(indices[row]);
    std::transform(
        sample.pixels.begin(), sample.pixels.end(),
        images + row * image_elements_constant,
        [](std::uint8_t pixel) { return pixel / max_pixel_value_constant; });
    labels[row] = sample.label;
  }
}

ImageTransform MakeTransform(std::uint32_t seed, std::size_t epoch,
                             std::size_t index) {
  if (epoch == 0) {
    return {};
  }
  constexpr int span = 2 * crop_padding_constant + 1;
  std::uint32_t code = seed + epoch * 0x9e3779b9u + index;
  code = (code ^ (code >> 16)) * 0x7feb352du;
  code = (code ^ (code >> 15)) * 0x846ca68bu;
  code ^= code >> 16;
  return {static_cast<int>((code >> 1) % span) - crop_padding_constant,
          static_cast<int>((code >> 1) / span % span) - crop_padding_constant,
          (code & 1) != 0};
}

namespace {
void NormalizeImage(const CifarSample &sample, int dx, int dy, bool flip,
                    float *&images) {
  constexpr int side = image_size_constant;
  for (int c = 0; c < image_channels_constant; ++c) {
    const auto *pixels = sample.pixels.data() + c * side * side;
    for (int y = 0; y < side; ++y) {
      const int sy = y + dy;
      for (int x = 0; x < side; ++x) {
        const int sx = (flip ? side - 1 - x : x) + dx;
        const float value =
            sy >= 0 && sy < side && sx >= 0 && sx < side
                ? pixels[sy * side + sx] / max_pixel_value_constant
                : 0.0f;
        *images++ =
            (value - channel_mean_constant[c]) / channel_std_constant[c];
      }
    }
  }
}
}  // namespace

void PrepareNormalizedBatch(const std::vector<CifarSample> &samples,
                            const std::size_t *indices, std::size_t count,
                            float *images, int *labels, std::uint32_t seed,
                            std::size_t epoch) {
  for (std::size_t i = 0; i < count; ++i) {
    const auto &sample = samples.at(indices[i]);
    labels[i] = sample.label;
    const auto [dx, dy, flip] = MakeTransform(seed, epoch, indices[i]);
    NormalizeImage(sample, dx, dy, flip, images);
  }
}

}  // namespace lab5
