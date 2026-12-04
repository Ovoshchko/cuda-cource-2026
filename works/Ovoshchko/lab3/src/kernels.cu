#include <stdexcept>

#include "cuda_check.h"
#include "kernels.h"

namespace {

constexpr unsigned int grayscale_block_size = 256;
constexpr unsigned int warp_size = 32;
constexpr unsigned int packed_rows_per_thread = 2;
constexpr unsigned int overlap_rows_per_thread = 4;
constexpr unsigned int warp_output_columns = warp_size - 2;
constexpr unsigned int shared_pixels_per_thread = 4;

__device__ __forceinline__ std::uint32_t LoadPackedColumn(
    const std::uint8_t *input, std::size_t index, unsigned int w,
    unsigned int y, unsigned int h) {
  const std::uint32_t top = y > 0 ? input[index - w] : 0;
  const std::uint32_t first = input[index];
  const std::uint32_t second = y + 1 < h ? input[index + w] : 0;
  const std::uint32_t bottom =
      y + 2 < h ? input[index + 2 * static_cast<std::size_t>(w)] : 0;

  return top | (first << 8) | (second << 16) | (bottom << 24);
}

__device__ __forceinline__ std::uint8_t SobelMagnitude(int gx, int gy) {
  const float magnitude = sqrtf(static_cast<float>(gx * gx + gy * gy));
  return static_cast<std::uint8_t>(fminf(magnitude + 0.5f, 255.0f));
}

__device__ __forceinline__ std::uint8_t PackedSobelMagnitude(
    std::uint32_t left, std::uint32_t center, std::uint32_t right) {
  const int a = left & 0xFF;
  const int b = center & 0xFF;
  const int c = right & 0xFF;
  const int d = (left >> 8) & 0xFF;
  const int f = (right >> 8) & 0xFF;
  const int g = (left >> 16) & 0xFF;
  const int h = (center >> 16) & 0xFF;
  const int i = (right >> 16) & 0xFF;

  const int gx = c + 2 * f + i - a - 2 * d - g;
  const int gy = g + 2 * h + i - a - 2 * b - c;
  return SobelMagnitude(gx, gy);
}

__global__ void GrayscaleKernel(const std::uint8_t *__restrict__ rgb,
                                std::uint8_t *__restrict__ gray,
                                std::size_t pixel_count) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  if (index >= pixel_count) {
    return;
  }

  const std::uint8_t r = rgb[3 * index];
  const std::uint8_t g = rgb[3 * index + 1];
  const std::uint8_t b = rgb[3 * index + 2];

  gray[index] =
      static_cast<std::uint8_t>((299 * r + 587 * g + 114 * b + 500) / 1000);
}

__global__ void SobelGlobalKernel(const std::uint8_t *__restrict__ input,
                                  std::uint8_t *__restrict__ output,
                                  ImageShape shape) {
  const int w = shape.width;
  const int h = shape.height;

  const auto x = blockIdx.x * blockDim.x + threadIdx.x;
  const auto y = blockIdx.y * blockDim.y + threadIdx.y;

  if (x >= shape.width || y >= shape.height) {
    return;
  }

  const auto index = static_cast<std::size_t>(y) * shape.width + x;

  if (x == 0 || x == w - 1 || y == 0 || y == h - 1) {
    output[index] = 0;
    return;
  }

  const std::uint8_t a = input[index - w - 1];
  const std::uint8_t b = input[index - w];
  const std::uint8_t c = input[index - w + 1];

  const std::uint8_t d = input[index - 1];
  const std::uint8_t f = input[index + 1];

  const std::uint8_t g = input[index + w - 1];
  const std::uint8_t bottom_center = input[index + w];
  const std::uint8_t i = input[index + w + 1];

  const int gx = c + 2 * f + i - a - 2 * d - g;
  const int gy = g + 2 * bottom_center + i - a - 2 * b - c;

  const float magnitude = sqrtf(static_cast<float>(gx * gx + gy * gy));

  output[index] = static_cast<std::uint8_t>(fminf(magnitude + 0.5f, 255.0f));
}

__device__ __forceinline__ std::uint32_t LoadSobelTileWord(
    const std::uint8_t *input, unsigned int w, unsigned int h, unsigned int x,
    unsigned int y) {
  if (x >= w || y >= h) {
    return 0;
  }

  const auto index = static_cast<std::size_t>(y) * w + x;
  if (w - x >= shared_pixels_per_thread && index % sizeof(std::uint32_t) == 0) {
    return *reinterpret_cast<const std::uint32_t *>(input + index);
  }

  std::uint32_t word = 0;
#pragma unroll
  for (unsigned int i = 0; i < shared_pixels_per_thread; ++i) {
    if (x + i < w) {
      word |= static_cast<std::uint32_t>(input[index + i]) << (8 * i);
    }
  }
  return word;
}

__device__ __forceinline__ void StoreSobelTileWord(std::uint8_t *output,
                                                   std::size_t index,
                                                   unsigned int remaining,
                                                   std::uint32_t word) {
  if (remaining >= shared_pixels_per_thread &&
      index % sizeof(std::uint32_t) == 0) {
    *reinterpret_cast<std::uint32_t *>(output + index) = word;
    return;
  }

#pragma unroll
  for (unsigned int i = 0; i < shared_pixels_per_thread; ++i) {
    if (i < remaining) {
      output[index + i] = static_cast<std::uint8_t>(word >> (8 * i));
    }
  }
}

__device__ __forceinline__ std::uint64_t LoadSobelTileWindow(
    const std::uint32_t *words) {
  // Keep four center pixels and one neighboring pixel on either side.
  return (words[0] >> 24) | (static_cast<std::uint64_t>(words[1]) << 8) |
         (static_cast<std::uint64_t>(words[2] & 0xFF) << 40);
}

template <int BX, int BY>
__device__ __forceinline__ void LoadSobelTileHalo(
    const std::uint8_t *input, std::uint32_t (&tile)[BY + 2][BX + 2],
    unsigned int w, unsigned int h, unsigned int origin_x,
    unsigned int origin_y) {
  constexpr int row_halo_words = 2 * BX;
  constexpr int halo_words = row_halo_words + 2 * (BY + 2);
  const int tid = threadIdx.y * BX + threadIdx.x;

  if (tid < row_halo_words) {
    const int lx = tid % BX;
    const int ly = tid < BX ? 0 : BY + 1;
    tile[ly][lx + 1] =
        LoadSobelTileWord(input, w, h, origin_x + lx * shared_pixels_per_thread,
                          origin_y + ly - 1U);
  } else if (tid < halo_words) {
    // The side columns include the corners and contribute one byte each.
    const int side = tid - row_halo_words;
    const bool left = side % 2 == 0;
    const int ly = side / 2;
    const auto x =
        left ? origin_x - 1U : origin_x + BX * shared_pixels_per_thread;
    const auto y = origin_y + ly - 1U;
    const auto pixel =
        x < w && y < h ? input[static_cast<std::size_t>(y) * w + x] : 0;
    tile[ly][left ? 0 : BX + 1] = static_cast<std::uint32_t>(pixel)
                                  << (left ? 24 : 0);
  }
}

template <int BX, int BY>
__global__ void SobelSharedKernel(const std::uint8_t *input,
                                  std::uint8_t *output, ImageShape shape) {
  __shared__ std::uint32_t tile[BY + 2][BX + 2];

  const unsigned int w = shape.width;
  const unsigned int h = shape.height;

  const int tx = threadIdx.x;
  const int ty = threadIdx.y;

  constexpr unsigned int tile_width = BX * shared_pixels_per_thread;
  const unsigned int origin_x = blockIdx.x * tile_width;
  const unsigned int origin_y = blockIdx.y * BY;
  const unsigned int x = origin_x + tx * shared_pixels_per_thread;
  const unsigned int y = origin_y + ty;

  tile[ty + 1][tx + 1] = LoadSobelTileWord(input, w, h, x, y);
  LoadSobelTileHalo<BX, BY>(input, tile, w, h, origin_x, origin_y);
  __syncthreads();

  if (x >= w || y >= h) {
    return;
  }

  const auto index = static_cast<std::size_t>(y) * w + x;

  std::uint32_t result = 0;
  if (y > 0 && y + 1 < h) {
    const auto top = LoadSobelTileWindow(&tile[ty][tx]);
    const auto middle = LoadSobelTileWindow(&tile[ty + 1][tx]);
    const auto bottom = LoadSobelTileWindow(&tile[ty + 2][tx]);
#pragma unroll
    for (unsigned int i = 0; i < shared_pixels_per_thread; ++i) {
      if (x + i > 0 && x + i + 1 < w) {
        const unsigned int shift = 8 * i;
        // Transposing the window swaps Gx and Gy and preserves the magnitude.
        const auto pixel = PackedSobelMagnitude(top >> shift, middle >> shift,
                                                bottom >> shift);
        result |= static_cast<std::uint32_t>(pixel) << shift;
      }
    }
  }
  StoreSobelTileWord(output, index, w - x, result);
}

__device__ __forceinline__ void StorePackedSobelPair(std::uint32_t left,
                                                     std::uint32_t center,
                                                     std::uint32_t right,
                                                     std::uint8_t *output,
                                                     unsigned int stride) {
  const int left0 = left & 0xFF;
  const int left1 = (left >> 8) & 0xFF;
  const int left2 = (left >> 16) & 0xFF;
  const int left3 = left >> 24;
  const int right0 = right & 0xFF;
  const int right1 = (right >> 8) & 0xFF;
  const int right2 = (right >> 16) & 0xFF;
  const int right3 = right >> 24;

  const int diff0 = right0 - left0;
  const int diff1 = right1 - left1;
  const int diff2 = right2 - left2;
  const int diff3 = right3 - left3;
  const int sum0 = left0 + 2 * static_cast<int>(center & 0xFF) + right0;
  const int sum1 = left1 + 2 * static_cast<int>((center >> 8) & 0xFF) + right1;
  const int sum2 = left2 + 2 * static_cast<int>((center >> 16) & 0xFF) + right2;
  const int sum3 = left3 + 2 * static_cast<int>(center >> 24) + right3;

  output[0] = SobelMagnitude(diff0 + 2 * diff1 + diff2, sum2 - sum0);
  output[stride] = SobelMagnitude(diff1 + 2 * diff2 + diff3, sum3 - sum1);
}

struct SobelRow {
  int difference;
  int sum;
};

__device__ __forceinline__ SobelRow UnpackSobelRow(std::uint64_t left,
                                                   std::uint64_t center,
                                                   std::uint64_t right) {
  const int l = left & 0xFF;
  const int c = center & 0xFF;
  const int r = right & 0xFF;
  return {r - l, l + 2 * c + r};
}

__device__ __forceinline__ void StorePackedSobelStrip(
    std::uint64_t left, std::uint64_t center, std::uint64_t right,
    std::uint8_t *output, unsigned int w, unsigned int h, unsigned int x,
    unsigned int y) {
  const bool interior_column = x > 0 && x + 1 < w;
  auto top = UnpackSobelRow(left, center, right);
  auto middle = UnpackSobelRow(left >> 8, center >> 8, right >> 8);

#pragma unroll
  for (unsigned int i = 0; i < overlap_rows_per_thread; ++i) {
    if (y + i >= h) {
      break;
    }
    const unsigned int shift = 8 * (i + 2);
    const auto bottom =
        UnpackSobelRow(left >> shift, center >> shift, right >> shift);
    const int gx = top.difference + 2 * middle.difference + bottom.difference;
    const int gy = bottom.sum - top.sum;
    output[static_cast<std::size_t>(i) * w] =
        interior_column && y + i > 0 && y + i + 1 < h ? SobelMagnitude(gx, gy)
                                                      : 0;
    top = middle;
    middle = bottom;
  }
}

__device__ __forceinline__ void SobelOverlappingWarp(const std::uint8_t *input,
                                                     std::uint8_t *output,
                                                     ImageShape shape) {
  const unsigned int w = shape.width;
  const unsigned int h = shape.height;
  const auto y =
      (blockIdx.y * blockDim.y + threadIdx.y) * overlap_rows_per_thread;
  if (y >= h) {
    return;
  }

  // Each warp stays in one row and its first and last lanes supply the halo.
  const auto lane = threadIdx.x % warp_size;
  const auto warp_x =
      blockIdx.x * (blockDim.x / warp_size) + threadIdx.x / warp_size;
  const auto x = warp_x * warp_output_columns + lane - 1U;
  const auto index = static_cast<std::size_t>(y) * w + x;
  constexpr unsigned int mask = ~0U;

  const std::uint32_t center =
      x < w ? LoadPackedColumn(input, index, w, y, h) : 0;
  const std::uint32_t left = __shfl_up_sync(mask, center, 1);
  const std::uint32_t right = __shfl_down_sync(mask, center, 1);
  const auto stride = static_cast<std::size_t>(w);
  const std::uint32_t next = x < w && y + 3 < h ? input[index + 3 * stride] : 0;
  const std::uint32_t last = x < w && y + 4 < h ? input[index + 4 * stride] : 0;
  const std::uint32_t tail = next | (last << 8);
  const std::uint32_t left_tail = __shfl_up_sync(mask, tail, 1);
  const std::uint32_t right_tail = __shfl_down_sync(mask, tail, 1);

  if (x >= w || lane == 0 || lane == warp_size - 1) {
    return;
  }
  StorePackedSobelStrip(left | (static_cast<std::uint64_t>(left_tail) << 32),
                        center | (static_cast<std::uint64_t>(tail) << 32),
                        right | (static_cast<std::uint64_t>(right_tail) << 32),
                        output + index, w, h, x, y);
}

__device__ __forceinline__ void SobelPairWithDirectHalo(
    const std::uint8_t *input, std::uint8_t *output, ImageShape shape) {
  const unsigned int w = shape.width;
  const unsigned int h = shape.height;
  const auto x = blockIdx.x * blockDim.x + threadIdx.x;
  const auto y =
      (blockIdx.y * blockDim.y + threadIdx.y) * packed_rows_per_thread;
  const unsigned int mask = __ballot_sync(__activemask(), x < w && y < h);
  if (x >= w || y >= h) {
    return;
  }

  const auto index = static_cast<std::size_t>(y) * w + x;
  const auto lane = (threadIdx.y * blockDim.x + threadIdx.x) % warp_size;
  const std::uint32_t center = LoadPackedColumn(input, index, w, y, h);
  std::uint32_t left = __shfl_up_sync(mask, center, 1);
  std::uint32_t right = __shfl_down_sync(mask, center, 1);

  const bool interior_column = x > 0 && x + 1 < w;
  if (interior_column && (threadIdx.x == 0 || lane == 0)) {
    left = LoadPackedColumn(input, index - 1, w, y, h);
  }
  if (interior_column &&
      (threadIdx.x == blockDim.x - 1 || lane == warp_size - 1)) {
    right = LoadPackedColumn(input, index + 1, w, y, h);
  }

  const bool has_second_row = y + 1 < h;
  const bool first_interior = interior_column && y > 0 && has_second_row;
  const bool second_interior = interior_column && y + 2 < h;
  if (first_interior && second_interior) {
    StorePackedSobelPair(left, center, right, output + index, w);
    return;
  }

  output[index] =
      first_interior ? PackedSobelMagnitude(left, center, right) : 0;
  if (has_second_row) {
    // The lowest byte holds the top row of the first window.
    output[index + w] =
        second_interior
            ? PackedSobelMagnitude(left >> 8, center >> 8, right >> 8)
            : 0;
  }
}

template <bool OverlapWarps>
__global__ void SobelPackedShuffleKernel(const std::uint8_t *input,
                                         std::uint8_t *output,
                                         ImageShape shape) {
  if constexpr (OverlapWarps) {
    SobelOverlappingWarp(input, output, shape);
  } else {
    SobelPairWithDirectHalo(input, output, shape);
  }
}

unsigned int BlockCount(int pixels, unsigned int threads) {
  return 1 + (static_cast<unsigned int>(pixels) - 1) / threads;
}

void LaunchSharedSobel(const std::uint8_t *input, std::uint8_t *output,
                       ImageShape shape, dim3 grid, dim3 block) {
  if (block.x == 8 && block.y == 8) {
    SobelSharedKernel<8, 8><<<grid, block>>>(input, output, shape);
  } else if (block.x == 16 && block.y == 16) {
    SobelSharedKernel<16, 16><<<grid, block>>>(input, output, shape);
  } else if (block.x == 32 && block.y == 8) {
    SobelSharedKernel<32, 8><<<grid, block>>>(input, output, shape);
  } else {
    throw std::invalid_argument("Shared mode supports blocks 8x8, 16x16, 32x8");
  }
}

}  // namespace

void LaunchGrayscale(const std::uint8_t *rgb, std::uint8_t *gray,
                     std::size_t pixel_count) {
  const auto blocks =
      static_cast<unsigned int>(1 + (pixel_count - 1) / grayscale_block_size);
  GrayscaleKernel<<<blocks, grayscale_block_size>>>(rgb, gray, pixel_count);
  CUDA_CHECK(cudaGetLastError());
}

void LaunchSobel(const std::uint8_t *input, std::uint8_t *output,
                 ImageShape shape, SobelMode mode, dim3 block) {
  const dim3 grid(BlockCount(shape.width, block.x),
                  BlockCount(shape.height, block.y));
  switch (mode) {
    case SobelMode::kGlobal:
      SobelGlobalKernel<<<grid, block>>>(input, output, shape);
      break;
    case SobelMode::kShared:
      LaunchSharedSobel(
          input, output, shape,
          dim3(BlockCount(shape.width, block.x * shared_pixels_per_thread),
               grid.y),
          block);
      break;
    case SobelMode::kPackedShuffle: {
      if (block.x % warp_size == 0) {
        const auto columns = BlockCount(
            shape.width, (block.x / warp_size) * warp_output_columns);
        const auto rows =
            BlockCount(shape.height, block.y * overlap_rows_per_thread);
        SobelPackedShuffleKernel<true>
            <<<dim3(columns, rows), block>>>(input, output, shape);
      } else {
        const auto rows =
            BlockCount(shape.height, block.y * packed_rows_per_thread);
        SobelPackedShuffleKernel<false>
            <<<dim3(grid.x, rows), block>>>(input, output, shape);
      }
      break;
    }
  }
  CUDA_CHECK(cudaGetLastError());
}
