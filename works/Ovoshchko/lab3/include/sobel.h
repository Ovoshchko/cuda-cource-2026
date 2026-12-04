#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>

#include "image_shape.h"
#include "sobel_mode.h"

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
