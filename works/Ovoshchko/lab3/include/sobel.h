#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string_view>

#include "image_shape.h"

enum class SobelMode { kGlobal, kShared, kPackedShuffle };

struct SobelVariant {
  SobelMode mode;
  std::string_view name;
};

inline constexpr SobelVariant kSobelVariants[] = {
    {SobelMode::kGlobal, "global"},
    {SobelMode::kShared, "shared"},
    {SobelMode::kPackedShuffle, "packed-shuffle"},
};

SobelMode ParseSobelMode(std::string_view name);

class DeviceImage {
 public:
  explicit DeviceImage(ImageShape shape);
  DeviceImage(const DeviceImage &) = delete;
  DeviceImage &operator=(const DeviceImage &) = delete;

  void Upload(const std::uint8_t *pixels, int channels);
  void ClearOutput(std::uint8_t value) const;
  void Launch(SobelMode mode, dim3 block) const;
  void Download(std::uint8_t *output) const;

 private:
  using DeviceBuffer = std::unique_ptr<std::uint8_t, decltype(&cudaFree)>;
  void UploadRgb(const std::uint8_t *pixels);

  ImageShape shape_;
  DeviceBuffer input_;
  DeviceBuffer output_;
};
