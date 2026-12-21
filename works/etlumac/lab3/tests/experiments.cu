// Эксперименты вместо профилировщика: понять, куда уходит время в ядрах
// Собеля. Сравниваем на одной картинке (блок 16 x 16, 8 строк на поток у
// shared - те же параметры, что использует настоящее shared-ядро):
//   copy        - просто копирует картинку (нижняя граница: один байт на
//                 поток, никакой математики)
//   global      - наше ядро global
//   shared_load - shared-ядро без математики: грузит тайл с рамкой (та же
//                 построчная загрузка, что в настоящем shared), ждёт на
//                 барьере и просто копирует свои пиксели из тайла
//   shared      - наше ядро shared
// Если global ~ copy, то математика почти ничего не стоит. Если shared_load ~
// shared, то всё время уходит на загрузку тайла и барьер, а не на счёт.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

#include "sobel.h"

namespace {

constexpr int warmup_runs = 3;
constexpr int timed_runs = 20;
constexpr int block_size = 16;
constexpr int rows_per_thread = 8;
constexpr int tile_width = block_size + 2;
constexpr int tile_height = block_size * rows_per_thread + 2;

void Check(cudaError_t err) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
    std::exit(1);
  }
}

// Читает пиксель (x, y) из глобальной памяти, 0 за границей картинки. Копия
// одноимённой функции из kernels.cu: там она лежит в анонимном namespace
// другого файла, отсюда не видна.
__device__ unsigned char LoadPixel(const unsigned char* input, int x, int y,
                                   int width, int height) {
  if (x < 0 || x >= width || y < 0 || y >= height) {
    return 0;
  }
  return input[y * width + x];
}

// Просто копирует пиксель: один поток - один байт.
__global__ void CopyKernel(const unsigned char* input, unsigned char* output,
                           int width, int height) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }
  output[y * width + x] = input[y * width + x];
}

// Та же построчная загрузка тайла, что в настоящем SobelSharedKernel (без
// деления и остатка), но вместо Собеля просто копирует свои rows_per_thread
// пикселей столбца из тайла в output.
__global__ void SharedLoadKernel(const unsigned char* input,
                                 unsigned char* output, int width, int height) {
  __shared__ unsigned char tile[tile_height][tile_width];

  int x = blockIdx.x * block_size + threadIdx.x;
  int y0 = blockIdx.y * block_size * rows_per_thread;

  for (int r = threadIdx.y; r < tile_height; r += block_size) {
    tile[r][threadIdx.x + 1] = LoadPixel(input, x, y0 - 1 + r, width, height);
  }
  if (threadIdx.x < 2) {
    int col = threadIdx.x == 0 ? 0 : tile_width - 1;
    int source_x =
        blockIdx.x * block_size + (threadIdx.x == 0 ? -1 : block_size);
    for (int r = threadIdx.y; r < tile_height; r += block_size) {
      tile[r][col] = LoadPixel(input, source_x, y0 - 1 + r, width, height);
    }
  }
  __syncthreads();

  if (x >= width) {
    return;
  }
#pragma unroll
  for (int i = 0; i < rows_per_thread; ++i) {
    int y = y0 + threadIdx.y * rows_per_thread + i;
    if (y >= height) {
      return;
    }
    output[y * width + x] =
        tile[threadIdx.y * rows_per_thread + i + 1][threadIdx.x + 1];
  }
}

// Время одного запуска (мс): launch запускает ядро, мерим cudaEvent.
float TimeLaunch(const std::function<void()>& launch) {
  cudaEvent_t start;
  cudaEvent_t stop;
  Check(cudaEventCreate(&start));
  Check(cudaEventCreate(&stop));
  Check(cudaEventRecord(start));
  launch();
  Check(cudaGetLastError());
  Check(cudaEventRecord(stop));
  Check(cudaEventSynchronize(stop));
  float milliseconds = 0.0f;
  Check(cudaEventElapsedTime(&milliseconds, start, stop));
  Check(cudaEventDestroy(start));
  Check(cudaEventDestroy(stop));
  return milliseconds;
}

// Прогрев, 20 замеров, печать медианы и скорости: считаем, что ядро читает и
// пишет по одному байту на пиксель (2 * width * height байт).
// run делает один запуск и возвращает время в миллисекундах.
void Bench(const char* name, int size, const std::function<float()>& run) {
  for (int i = 0; i < warmup_runs; ++i) {
    run();
  }
  std::vector<float> times;
  for (int i = 0; i < timed_runs; ++i) {
    times.push_back(run());
  }
  std::sort(times.begin(), times.end());
  const double median = times[times.size() / 2];
  const double gigabytes = 2.0 * size * size / 1e9;
  std::printf("%5d  %-12s %.4f ms  %6.1f GB/s\n", size, name, median,
              gigabytes / (median / 1000.0));
}

}  // namespace

int main() {
  for (int size : {2048, 4096}) {
    const size_t bytes = static_cast<size_t>(size) * size;
    std::vector<unsigned char> input(bytes);
    for (size_t i = 0; i < bytes; ++i) {
      input[i] = static_cast<unsigned char>(std::rand() % 256);
    }
    unsigned char* d_input = nullptr;
    unsigned char* d_output = nullptr;
    Check(cudaMalloc(&d_input, bytes));
    Check(cudaMalloc(&d_output, bytes));
    Check(cudaMemcpy(d_input, input.data(), bytes, cudaMemcpyHostToDevice));

    dim3 copy_block(block_size, block_size);
    dim3 copy_grid((size + block_size - 1) / block_size,
                   (size + block_size - 1) / block_size);
    dim3 shared_block(block_size, block_size);
    int rows_per_block = block_size * rows_per_thread;
    dim3 shared_grid((size + block_size - 1) / block_size,
                     (size + rows_per_block - 1) / rows_per_block);

    Bench("copy", size, [&] {
      return TimeLaunch([&] {
        CopyKernel<<<copy_grid, copy_block>>>(d_input, d_output, size, size);
      });
    });
    Bench("global", size, [&] {
      return TimeSobelKernel(d_input, d_output, size, size,
                             SobelVariant::kGlobal, block_size, block_size);
    });
    Bench("shared_load", size, [&] {
      return TimeLaunch([&] {
        SharedLoadKernel<<<shared_grid, shared_block>>>(d_input, d_output, size,
                                                        size);
      });
    });
    Bench("shared", size, [&] {
      return TimeSobelKernel(d_input, d_output, size, size,
                             SobelVariant::kShared, block_size, block_size);
    });
    std::printf("\n");

    Check(cudaFree(d_input));
    Check(cudaFree(d_output));
  }
  return 0;
}