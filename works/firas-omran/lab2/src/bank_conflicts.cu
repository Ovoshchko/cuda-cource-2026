#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "benchmark.h"

namespace {

constexpr int tile_size = 32;
constexpr int block_rows = 8;
constexpr int width = 4096;

template <int padding>
__global__ void TransposeKernel(const float* input, float* output) {
  __shared__ float tile[tile_size][tile_size + padding];
  const unsigned tx = threadIdx.x;
  const unsigned ty = threadIdx.y;
  const unsigned in_x = blockIdx.x * tile_size + tx;
  const unsigned in_y = blockIdx.y * tile_size + ty;
  for (int i = 0; i < tile_size; i += block_rows) {
    tile[ty + i][tx] = input[(in_y + i) * width + in_x];
  }
  __syncthreads();
  const unsigned out_x = blockIdx.y * tile_size + tx;
  const unsigned out_y = blockIdx.x * tile_size + ty;
  for (int i = 0; i < tile_size; i += block_rows) {
    output[(out_y + i) * width + out_x] = tile[tx][ty + i];
  }
}

template <int padding>
void LaunchTranspose(const DeviceBuffer& input, const DeviceBuffer& output) {
  const dim3 blocks(width / tile_size, width / tile_size);
  const dim3 threads(tile_size, block_rows);
  TransposeKernel<padding><<<blocks, threads>>>(input.Data(), output.Data());
  CheckCuda(cudaGetLastError(), "transpose launch");
}

void CheckTranspose(const std::vector<float>& input,
                    const std::vector<float>& output) {
  for (std::size_t row = 0; row < width; ++row) {
    for (std::size_t col = 0; col < width; ++col) {
      if (output[row * width + col] != input[col * width + row]) {
        throw std::runtime_error("Incorrect transpose in bank experiment");
      }
    }
  }
}

template <int padding>
void BenchmarkTranspose(const DeviceBuffer& input, const DeviceBuffer& output,
                        const std::vector<float>& host_input) {
  const float ms = Measure([&] { LaunchTranspose<padding>(input, output); });
  std::vector<float> host_output(host_input.size());
  output.Download(host_output.data());
  CheckTranspose(host_input, host_output);
  std::cout << "| 32x" << tile_size + padding << " | "
            << sizeof(float) * tile_size * (tile_size + padding) << " | " << ms
            << " | да |\n";
}

}  // namespace

void RunBankExperiment() {
  const std::size_t count = static_cast<std::size_t>(width) * width;
  std::vector<float> host_input(count);
  for (std::size_t i = 0; i < count; ++i) {
    host_input[i] = static_cast<float>(i % 65521);
  }
  const DeviceBuffer input(count);
  const DeviceBuffer output(count);
  input.Upload(host_input.data());
  std::cout << "\nBank conflicts: transpose " << width << 'x' << width
            << ", block 32x8\n\n"
            << "| Shared tile | Shared, байт | Время, мс | Проверка |\n"
            << "| --- | --- | --- | --- |\n";
  BenchmarkTranspose<0>(input, output, host_input);
  BenchmarkTranspose<1>(input, output, host_input);
}
