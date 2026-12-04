#include <cstddef>
#include <limits>

#include "texture.h"

namespace {

__global__ void MatmulTextureKernel(cudaTextureObject_t tex_a,
                                    cudaTextureObject_t tex_b, float *c,
                                    std::size_t m, std::size_t k,
                                    std::size_t n) {
  const std::size_t first_row =
      static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  const std::size_t first_col =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t row_step = static_cast<std::size_t>(gridDim.y) * blockDim.y;
  const std::size_t col_step = static_cast<std::size_t>(gridDim.x) * blockDim.x;

  for (std::size_t row = first_row; row < m; row += row_step) {
    for (std::size_t col = first_col; col < n; col += col_step) {
      float sum = 0.0f;
      for (std::size_t i = 0; i < k; ++i) {
        const float val_a =
            tex1Dfetch<float>(tex_a, static_cast<int>(row * k + i));
        const float val_b =
            tex1Dfetch<float>(tex_b, static_cast<int>(i * n + col));
        sum += val_a * val_b;
      }
      c[row * n + col] = sum;
    }
  }
}

cudaError_t CreateLinearTexture(const float *ptr, std::size_t count,
                                cudaTextureObject_t *object) {
  if (count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
    return cudaErrorInvalidValue;
  }
  cudaResourceDesc resource{};
  resource.resType = cudaResourceTypeLinear;
  resource.res.linear.devPtr = const_cast<float *>(ptr);
  resource.res.linear.desc = cudaCreateChannelDesc<float>();
  resource.res.linear.sizeInBytes = count * sizeof(float);

  cudaTextureDesc texture{};
  texture.readMode = cudaReadModeElementType;
  return cudaCreateTextureObject(object, &resource, &texture, nullptr);
}

}  // namespace

TextureInputs::~TextureInputs() {
  if (tex_b_ != 0) {
    cudaDestroyTextureObject(tex_b_);
  }
  if (tex_a_ != 0) {
    cudaDestroyTextureObject(tex_a_);
  }
}

cudaError_t TextureInputs::Initialize(const float *a, const float *b,
                                      const MatrixShape &shape) {
  constexpr auto kMaxElements =
      static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1;
  if (tex_a_ != 0 || a == nullptr || b == nullptr || shape.m == 0 ||
      shape.k == 0 || shape.n == 0 || shape.m > kMaxElements / shape.k ||
      shape.k > kMaxElements / shape.n) {
    return cudaErrorInvalidValue;
  }

  cudaTextureObject_t tex_a = 0;
  auto status = CreateLinearTexture(a, shape.m * shape.k, &tex_a);
  if (status != cudaSuccess) {
    return status;
  }
  cudaTextureObject_t tex_b = 0;
  status = CreateLinearTexture(b, shape.k * shape.n, &tex_b);
  if (status != cudaSuccess) {
    cudaDestroyTextureObject(tex_a);
    return status;
  }
  tex_a_ = tex_a;
  tex_b_ = tex_b;
  shape_ = shape;
  return cudaSuccess;
}

cudaError_t RunTexture(const TextureInputs &inputs, float *c,
                       const LaunchConfig &config) {
  if (inputs.tex_a_ == 0 || c == nullptr) {
    return cudaErrorInvalidValue;
  }
  const auto &shape = inputs.shape_;
  MatmulTextureKernel<<<config.grid, config.block, config.shared_mem>>>(
      inputs.tex_a_, inputs.tex_b_, c, shape.m, shape.k, shape.n);
  return cudaGetLastError();
}

cudaError_t RunTexture(const float *a, const float *b, float *c,
                       const MatrixShape &shape, const LaunchConfig &config) {
  TextureInputs inputs;
  const auto prepared = inputs.Initialize(a, b, shape);
  if (prepared != cudaSuccess) {
    return prepared;
  }
  const auto launched = RunTexture(inputs, c, config);
  const auto completed = cudaDeviceSynchronize();
  return launched != cudaSuccess ? launched : completed;
}
