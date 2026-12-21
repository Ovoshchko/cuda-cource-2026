#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "sobel.h"

namespace {

// Размер блока по умолчанию: 16 x 16 (его использует SobelOnGpu).
constexpr int default_block = 16;

// Сколько пикселей одного столбца подряд считает один поток в shared-ядре.
// Чем больше, тем меньше накладных расходов на тайл и барьер приходится на
// один пиксель (см. комментарий перед SobelSharedKernel).
constexpr int shared_rows = 8;

// Проверка кода ошибки CUDA: при ошибке печатаем сообщение и выходим с кодом 1.
void Check(cudaError_t err) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
    std::exit(1);
  }
}

// Считает выходной пиксель по 8 соседям (центральный пиксель умножается на 0).
// Её используют все ядра: они отличаются только тем, откуда берут пиксели.
__device__ unsigned char SobelValue(int top_left, int top, int top_right,
                                    int left, int right, int bottom_left,
                                    int bottom, int bottom_right) {
  // Маски Собеля.
  int gx =
      -top_left + top_right - 2 * left + 2 * right - bottom_left + bottom_right;
  int gy =
      -top_left - 2 * top - top_right + bottom_left + 2 * bottom + bottom_right;

  // Модуль градиента: округляем до ближайшего целого и ограничиваем сверху 255.
  float magnitude = sqrtf(static_cast<float>(gx * gx + gy * gy));
  int value = static_cast<int>(floorf(magnitude + 0.5f));
  if (value > 255) {
    value = 255;
  }
  return static_cast<unsigned char>(value);
}

// Читает пиксель (x, y) из глобальной памяти. Для координат за границей
// картинки возвращает 0.
__device__ unsigned char LoadPixel(const unsigned char* input, int x, int y,
                                   int width, int height) {
  if (x < 0 || x >= width || y < 0 || y >= height) {
    return 0;
  }
  return input[y * width + x];
}

// Ядро global: один поток считает один выходной пиксель (x, y).
// Все 9 пикселей окрестности читаются прямо из глобальной памяти.
__global__ void SobelGlobalKernel(const unsigned char* input,
                                  unsigned char* output, int width,
                                  int height) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }

  // На внешней рамке результат равен нулю.
  if (x == 0 || y == 0 || x == width - 1 || y == height - 1) {
    output[y * width + x] = 0;
    return;
  }

  output[y * width + x] =
      SobelValue(input[(y - 1) * width + (x - 1)], input[(y - 1) * width + x],
                 input[(y - 1) * width + (x + 1)], input[y * width + (x - 1)],
                 input[y * width + (x + 1)], input[(y + 1) * width + (x - 1)],
                 input[(y + 1) * width + x], input[(y + 1) * width + (x + 1)]);
}

// Грузит в shared-тайл прямоугольник kBlockX x (kBlockY * kRows) пикселей
// картинки плюс рамку в 1 пиксель вокруг. Без деления и остатка: столбец
// тела тайла всегда совпадает со столбцом потока (threadIdx.x), а строки
// идут с шагом kBlockY, пока не заполнят весь tile_height (заодно покрывает
// верхнюю и нижнюю строки рамки, так как r начинается с 0, а
// source_y = y0 - 1 + r). Левый и правый столбцы рамки грузят отдельно,
// силами только первых двух потоков каждой "полосы" блока.
template <int kBlockX, int kBlockY, int kRows>
__device__ void LoadTile(const unsigned char* input, int width, int height,
                         int x, int y0,
                         unsigned char tile[kBlockY * kRows + 2][kBlockX + 2]) {
  constexpr int tile_width = kBlockX + 2;
  constexpr int tile_height = kBlockY * kRows + 2;

  for (int r = threadIdx.y; r < tile_height; r += kBlockY) {
    int source_y = y0 - 1 + r;
    tile[r][threadIdx.x + 1] = LoadPixel(input, x, source_y, width, height);
  }

  if (threadIdx.x < 2) {
    int col = threadIdx.x == 0 ? 0 : tile_width - 1;
    int source_x = blockIdx.x * kBlockX + (threadIdx.x == 0 ? -1 : kBlockX);
    for (int r = threadIdx.y; r < tile_height; r += kBlockY) {
      int source_y = y0 - 1 + r;
      tile[r][col] = LoadPixel(input, source_x, source_y, width, height);
    }
  }
}

// Ядро shared: блок kBlockX x kBlockY потоков отвечает за прямоугольник
// kBlockX x (kBlockY * kRows) выходных пикселей. Тайл грузит LoadTile (см.
// выше).
//
// После барьера каждый поток считает kRows своих пикселей подряд вниз по
// столбцу, сдвигая окно 3 x 3 в регистрах: для следующего пикселя нужна
// только новая нижняя строка окна, а не вся окрестность заново. Это и даёт
// выигрыш по сравнению с прежней версией (там каждый поток считал ровно один
// пиксель, и накладные расходы на тайл с барьером делились на меньшее число
// пикселей).
template <int kBlockX, int kBlockY, int kRows>
__global__ void SobelSharedKernel(const unsigned char* input,
                                  unsigned char* output, int width,
                                  int height) {
  constexpr int tile_width = kBlockX + 2;
  constexpr int tile_height = kBlockY * kRows + 2;
  __shared__ unsigned char tile[tile_height][tile_width];

  int x = blockIdx.x * kBlockX + threadIdx.x;
  int y0 = blockIdx.y * kBlockY * kRows;  // первая строка картинки у блока

  LoadTile<kBlockX, kBlockY, kRows>(input, width, height, x, y0, tile);

  // Все потоки блока (в том числе те, у кого нет выходного пикселя) доходят
  // до барьера: после него весь тайл готов к чтению.
  __syncthreads();

  if (x >= width) {
    return;
  }

  // Окно 3 x 3 для первого из kRows пикселей этого потока: верхняя и средняя
  // строки тайла. Нижняя строка читается уже в цикле, на каждом шаге - новая.
  int col = threadIdx.x + 1;
  int first_row = threadIdx.y * kRows + 1;
  int top_left = tile[first_row - 1][col - 1];
  int top = tile[first_row - 1][col];
  int top_right = tile[first_row - 1][col + 1];
  int mid_left = tile[first_row][col - 1];
  int mid = tile[first_row][col];
  int mid_right = tile[first_row][col + 1];

#pragma unroll
  for (int i = 0; i < kRows; ++i) {
    int y = y0 + threadIdx.y * kRows + i;
    if (y >= height) {
      return;
    }
    int row = first_row + i + 1;
    int bottom_left = tile[row][col - 1];
    int bottom = tile[row][col];
    int bottom_right = tile[row][col + 1];

    // На внешней рамке результат равен нулю.
    if (x == 0 || y == 0 || x == width - 1 || y == height - 1) {
      output[y * width + x] = 0;
    } else {
      output[y * width + x] =
          SobelValue(top_left, top, top_right, mid_left, mid_right, bottom_left,
                     bottom, bottom_right);
    }

    // Окно съезжает на одну строку вниз: низ становится серединой, середина
    // становится верхом - их не нужно перечитывать из тайла заново.
    top_left = mid_left;
    top = mid;
    top_right = mid_right;
    mid_left = bottom_left;
    mid = bottom;
    mid_right = bottom_right;
  }
}

// Запускает shared-ядро с блоком kBlockX x kBlockY (и фиксированным
// shared_rows строк на поток).
template <int kBlockX, int kBlockY>
void LaunchShared(dim3 grid, const unsigned char* d_input,
                  unsigned char* d_output, int width, int height) {
  dim3 block(kBlockX, kBlockY);
  SobelSharedKernel<kBlockX, kBlockY, shared_rows>
      <<<grid, block>>>(d_input, d_output, width, height);
}

// Запускает нужное ядро с блоком block_x x block_y. Для global блоков по
// каждой оси столько, чтобы покрыть всю картинку. Для shared один блок
// покрывает block_x x (block_y * shared_rows) пикселей, поэтому блоков по оси
// Y меньше. Размер блока shared-ядра - параметр шаблона, поэтому
// поддерживаемые размеры перечислены здесь явно.
void LaunchKernel(SobelVariant variant, int block_x, int block_y,
                  const unsigned char* d_input, unsigned char* d_output,
                  int width, int height) {
  if (variant == SobelVariant::kGlobal) {
    dim3 block(block_x, block_y);
    dim3 grid((width + block_x - 1) / block_x,
              (height + block_y - 1) / block_y);
    SobelGlobalKernel<<<grid, block>>>(d_input, d_output, width, height);
  } else {
    int rows_per_block = block_y * shared_rows;
    dim3 grid((width + block_x - 1) / block_x,
              (height + rows_per_block - 1) / rows_per_block);
    if (block_x == 8 && block_y == 8) {
      LaunchShared<8, 8>(grid, d_input, d_output, width, height);
    } else if (block_x == 16 && block_y == 16) {
      LaunchShared<16, 16>(grid, d_input, d_output, width, height);
    } else if (block_x == 32 && block_y == 8) {
      LaunchShared<32, 8>(grid, d_input, d_output, width, height);
    } else if (block_x == 32 && block_y == 32) {
      LaunchShared<32, 32>(grid, d_input, d_output, width, height);
    } else {
      std::fprintf(stderr, "Unsupported block %dx%d for shared kernel\n",
                   block_x, block_y);
      std::exit(1);
    }
  }
  Check(cudaGetLastError());
}

}  // namespace

void SobelOnGpu(const std::vector<unsigned char>& input, int width, int height,
                SobelVariant variant, std::vector<unsigned char>* output) {
  const size_t bytes = static_cast<size_t>(width) * height;
  output->resize(bytes);

  // Память на GPU.
  unsigned char* d_input = nullptr;
  unsigned char* d_output = nullptr;
  Check(cudaMalloc(&d_input, bytes));
  Check(cudaMalloc(&d_output, bytes));

  // CPU -> GPU.
  Check(cudaMemcpy(d_input, input.data(), bytes, cudaMemcpyHostToDevice));

  // Запуск ядра с блоком по умолчанию.
  LaunchKernel(variant, default_block, default_block, d_input, d_output, width,
               height);

  // GPU -> CPU. Здесь же ждём окончания ядра.
  Check(cudaMemcpy(output->data(), d_output, bytes, cudaMemcpyDeviceToHost));
  Check(cudaDeviceSynchronize());

  Check(cudaFree(d_input));
  Check(cudaFree(d_output));
}

float TimeSobelKernel(const unsigned char* d_input, unsigned char* d_output,
                      int width, int height, SobelVariant variant, int block_x,
                      int block_y) {
  cudaEvent_t start;
  cudaEvent_t stop;
  Check(cudaEventCreate(&start));
  Check(cudaEventCreate(&stop));

  // Время считаем только вокруг запуска ядра, без копирований.
  Check(cudaEventRecord(start));
  LaunchKernel(variant, block_x, block_y, d_input, d_output, width, height);
  Check(cudaEventRecord(stop));
  Check(cudaEventSynchronize(stop));

  float milliseconds = 0.0f;
  Check(cudaEventElapsedTime(&milliseconds, start, stop));
  Check(cudaEventDestroy(start));
  Check(cudaEventDestroy(stop));
  return milliseconds;
}