// Замер времени ядер Собеля: global и shared, разные размеры картинки и
// блока. Мерим только ядро (cudaEvent). Выделение памяти и копирования
// CPU <-> GPU в время не входят: картинка один раз копируется на GPU до
// замеров. Для каждого варианта: 3 первых запуска (прогрев) печатаем
// отдельно, затем 20 замеряемых, по ним считаем медиану. Заодно каждый
// вариант сверяется с результатом global 16x16. Без аргументов гоняет все
// варианты. Для профилировщика можно запустить один:
//   ./build/bench <размер> <global|shared> <block_x> <block_y>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "sobel.h"

namespace {

constexpr int warmup_runs = 3;
constexpr int timed_runs = 20;

// Размеры картинок (квадратные), которые сравниваем.
constexpr int sizes[] = {512, 1024, 2048, 4096};

void Check(cudaError_t err) {
  if (err != cudaSuccess) {
    std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
    std::exit(1);
  }
}

const char* VariantName(SobelVariant variant) {
  return variant == SobelVariant::kShared ? "shared" : "global";
}

SobelVariant ParseVariant(const char* name) {
  return std::strcmp(name, "shared") == 0 ? SobelVariant::kShared
                                          : SobelVariant::kGlobal;
}

double Median(std::vector<float> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

// Замеряет один вариант. Возвращает true, если результат совпал с эталоном.
bool BenchVariant(SobelVariant variant, int block_x, int block_y, int size,
                  const unsigned char* d_input, unsigned char* d_output,
                  const std::vector<unsigned char>& expected) {
  float warmup[warmup_runs];
  for (int i = 0; i < warmup_runs; ++i) {
    warmup[i] = TimeSobelKernel(d_input, d_output, size, size, variant, block_x,
                                block_y);
  }
  std::vector<float> times;
  for (int i = 0; i < timed_runs; ++i) {
    times.push_back(TimeSobelKernel(d_input, d_output, size, size, variant,
                                    block_x, block_y));
  }

  // Результат последнего запуска сравниваем с эталоном.
  std::vector<unsigned char> result(expected.size());
  Check(cudaMemcpy(result.data(), d_output, result.size(),
                   cudaMemcpyDeviceToHost));
  const bool same = (result == expected);

  std::printf("%5d  %-6s %2dx%-2d  warmup %.3f %.3f %.3f  median %.4f ms  %s\n",
              size, VariantName(variant), block_x, block_y, warmup[0],
              warmup[1], warmup[2], Median(times), same ? "OK" : "MISMATCH");
  return same;
}

}  // namespace

int main(int argc, char** argv) {
  bool all_ok = true;

  // Что перебираем: по умолчанию всё, либо один вариант из аргументов.
  std::vector<int> size_list(std::begin(sizes), std::end(sizes));
  std::vector<std::vector<int>> block_list = {
      {8, 8}, {16, 16}, {32, 8}, {32, 32}};
  std::vector<SobelVariant> variant_list = {SobelVariant::kGlobal,
                                            SobelVariant::kShared};
  if (argc == 5) {
    size_list = {std::atoi(argv[1])};
    block_list = {{std::atoi(argv[3]), std::atoi(argv[4])}};
    variant_list = {ParseVariant(argv[2])};
  }

  for (int size : size_list) {
    const size_t bytes = static_cast<size_t>(size) * size;

    // Случайная картинка, одна на все варианты этого размера.
    std::vector<unsigned char> input(bytes);
    for (size_t i = 0; i < bytes; ++i) {
      input[i] = static_cast<unsigned char>(std::rand() % 256);
    }
    unsigned char* d_input = nullptr;
    unsigned char* d_output = nullptr;
    Check(cudaMalloc(&d_input, bytes));
    Check(cudaMalloc(&d_output, bytes));
    Check(cudaMemcpy(d_input, input.data(), bytes, cudaMemcpyHostToDevice));

    // Эталон: global с блоком 16x16.
    std::vector<unsigned char> expected;
    SobelOnGpu(input, size, size, SobelVariant::kGlobal, &expected);

    for (const auto& block : block_list) {
      for (SobelVariant variant : variant_list) {
        all_ok &= BenchVariant(variant, block[0], block[1], size, d_input,
                               d_output, expected);
      }
    }
    std::printf("\n");

    Check(cudaFree(d_input));
    Check(cudaFree(d_output));
  }

  std::printf(all_ok ? "ALL OK\n" : "FAILED\n");
  return all_ok ? 0 : 1;
}