#pragma once

#include "cuda_stream.h"
#include "io/cifar100.h"

namespace lab5 {

struct RawImage {
  std::uint8_t pixels[image_elements_constant];
  ImageTransform transform;
};

void PreprocessImages(const RawImage *input, float *output, std::size_t count,
                      bool normalized, CudaStream stream);

}  // namespace lab5
