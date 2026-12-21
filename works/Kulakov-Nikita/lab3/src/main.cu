#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../third_party/lodepng.h.inc"

void CheckCuda(cudaError_t error, const char* operation) {
  if (error != cudaSuccess) {
    std::cerr << operation << ": " << cudaGetErrorString(error) << '\n';
    std::exit(1);
  }
}

struct Options {
  std::string input;
  std::string output;
  std::string gray_output;
  std::string mode = "global";
  int block = 16;
  int repeat = 30;
  bool help = false;
};

struct DeviceBuffers {
  unsigned char* input = nullptr;
  unsigned char* global = nullptr;
  unsigned char* shared = nullptr;
  unsigned char* shared_opt = nullptr;
};

struct KernelTimings {
  double global = 0.0;
  double shared = 0.0;
  double shared_opt = 0.0;
};

struct ValidationResults {
  std::size_t shared_mismatches = 0;
  std::size_t shared_opt_mismatches = 0;
  int shared_max_error = 0;
  int shared_opt_max_error = 0;
};

void PrintHelp() {
  std::cout
      << "Usage: ./build/submission --input input.png --output output.png "
         "[options]\n\n"
      << "Options:\n"
      << "  --mode global|shared|shared_opt  Kernel variant (default: global)\n"
      << "  --block 8|16|32        Square CUDA block side (default: 16)\n"
      << "                         Warp mapping: global 32, shared 128 pixels "
         "per logical row\n"
      << "  Warmup launches: 5 (fixed); 20 launches per sample\n"
      << "  --repeat N             Timed samples (default: 30)\n"
      << "  --gray-output FILE     Save the grayscale image sent to the GPU\n"
      << "  --help                 Show this message\n\n"
      << "Input and output are PNG files. Output is 8-bit grayscale.\n"
      << "Grayscale: (299 * R + 587 * G + 114 * B + 500) / 1000.\n";
}

int ParseInt(const char* value, const char* name) {
  try {
    std::size_t used = 0;
    int result = std::stoi(value, &used);
    if (value[used] != '\0') {
      throw std::invalid_argument("trailing characters");
    }
    return result;
  } catch (...) {
    std::cerr << "Invalid value for " << name << ": " << value << '\n';
    std::exit(2);
  }
}

Options ParseOptions(int argc, char** argv) {
  Options options;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];

    if (arg == "--help") {
      options.help = true;
    } else if (arg == "--input" || arg == "--output" || arg == "--mode" ||
               arg == "--block" || arg == "--repeat" ||
               arg == "--gray-output") {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << arg << '\n';
        std::exit(2);
      }

      const char* value = argv[++i];
      if (arg == "--input") {
        options.input = value;
      } else if (arg == "--output") {
        options.output = value;
      } else if (arg == "--mode") {
        options.mode = value;
      } else if (arg == "--block") {
        options.block = ParseInt(value, "--block");
      } else if (arg == "--repeat") {
        options.repeat = ParseInt(value, "--repeat");
      } else {
        options.gray_output = value;
      }
    } else {
      std::cerr << "Unknown argument: " << arg << '\n';
      std::exit(2);
    }
  }

  return options;
}

bool ValidOptions(const Options& options) {
  bool valid_mode = options.mode == "global" || options.mode == "shared" ||
                    options.mode == "shared_opt";
  bool valid_block =
      options.block == 8 || options.block == 16 || options.block == 32;

  if (options.input.empty() || options.output.empty() || !valid_mode ||
      !valid_block || options.repeat < 1) {
    std::cerr << "Invalid arguments. Use --help.\n";
    return false;
  }

  return true;
}

void ReadPngGray(const std::string& path, int* width, int* height,
                 std::vector<unsigned char>* pixels) {
  std::vector<unsigned char> rgb;
  unsigned png_width = 0;
  unsigned png_height = 0;
  unsigned error =
      lodepng::decode(rgb, png_width, png_height, path, LCT_RGB, 8);

  if (error != 0) {
    std::cerr << "Cannot read PNG " << path << ": " << lodepng_error_text(error)
              << '\n';
    std::exit(2);
  }

  if (png_width == 0 || png_height == 0 ||
      png_width > static_cast<unsigned>(std::numeric_limits<int>::max()) ||
      png_height > static_cast<unsigned>(std::numeric_limits<int>::max())) {
    std::cerr << "Invalid PNG dimensions.\n";
    std::exit(2);
  }

  *width = static_cast<int>(png_width);
  *height = static_cast<int>(png_height);

  const std::size_t pixel_count =
      static_cast<std::size_t>(*width) * static_cast<std::size_t>(*height);
  if (pixel_count > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      rgb.size() != pixel_count * 3) {
    std::cerr << "Invalid PNG pixel buffer size.\n";
    std::exit(2);
  }

  pixels->resize(pixel_count);
  for (std::size_t i = 0; i < pixel_count; ++i) {
    const unsigned int red = rgb[3 * i];
    const unsigned int green = rgb[3 * i + 1];
    const unsigned int blue = rgb[3 * i + 2];
    const unsigned int gray =
        (299 * red + 587 * green + 114 * blue + 500) / 1000;
    (*pixels)[i] = static_cast<unsigned char>(gray);
  }
}

void WritePngGray(const std::string& path, int width, int height,
                  const std::vector<unsigned char>& pixels) {
  lodepng::State state;
  state.encoder.auto_convert = 0;
  state.info_raw.colortype = LCT_GREY;
  state.info_raw.bitdepth = 8;
  state.info_png.color.colortype = LCT_GREY;
  state.info_png.color.bitdepth = 8;
  state.info_png.color.key_defined = 0;

  std::vector<unsigned char> encoded;
  unsigned error =
      lodepng::encode(encoded, pixels, static_cast<unsigned>(width),
                      static_cast<unsigned>(height), state);
  if (error == 0) {
    error = lodepng::save_file(encoded, path);
  }
  if (error != 0) {
    std::cerr << "Cannot write PNG " << path << ": "
              << lodepng_error_text(error) << '\n';
    std::exit(1);
  }
}

__device__ __forceinline__ unsigned char MakeSobelMagnitude(int gx, int gy) {
  const int magnitude_squared = gx * gx + gy * gy;
  if (magnitude_squared >= 255 * 255) {
    return 255;
  }
  return static_cast<unsigned char>(
      floorf(sqrtf(static_cast<float>(magnitude_squared)) + 0.5f));
}

__device__ __forceinline__ unsigned char MakeSobelPixel(int p00, int p01,
                                                        int p02, int p10,
                                                        int p12, int p20,
                                                        int p21, int p22) {
  const int gx = -p00 + p02 - 2 * p10 + 2 * p12 - p20 + p22;
  const int gy = -p00 - 2 * p01 - p02 + p20 + 2 * p21 + p22;
  return MakeSobelMagnitude(gx, gy);
}

__device__ bool IsBorderPixel(int x, int y, int width, int height) {
  return width < 3 || height < 3 || x == 0 || y == 0 || x == width - 1 ||
         y == height - 1;
}

// Every warp processes 32 consecutive X coordinates from one logical row.
// The physical block remains square (8x8, 16x16 or 32x32), but its threads
// are mapped to a logical output tile of 32 x (threads_per_block / 32).
__global__ void SobelGlobalKernel(const unsigned char* input,
                                  unsigned char* output, int width,
                                  int height) {
  constexpr int warp_size = 32;
  int thread_id = static_cast<int>(threadIdx.y) * blockDim.x +
                  static_cast<int>(threadIdx.x);
  int lane_id = thread_id % warp_size;
  int warp_id = thread_id / warp_size;
  int warp_count = (blockDim.x * blockDim.y) / warp_size;

  int x = static_cast<int>(blockIdx.x) * warp_size + lane_id;
  int y = static_cast<int>(blockIdx.y) * warp_count + warp_id;

  if (x >= width || y >= height) {
    return;
  }
  if (IsBorderPixel(x, y, width, height)) {
    output[y * width + x] = 0;
    return;
  }

  int p00 = input[(y - 1) * width + x - 1];
  int p01 = input[(y - 1) * width + x];
  int p02 = input[(y - 1) * width + x + 1];
  int p10 = input[y * width + x - 1];
  int p12 = input[y * width + x + 1];
  int p20 = input[(y + 1) * width + x - 1];
  int p21 = input[(y + 1) * width + x];
  int p22 = input[(y + 1) * width + x + 1];

  output[y * width + x] =
      MakeSobelPixel(p00, p01, p02, p10, p12, p20, p21, p22);
}

// Each lane handles four horizontal pixels. A warp covers 128 pixels,
// and a 32-bit shared word corresponds to one lane, not one pixel.
constexpr int pixels_per_thread = 4;
constexpr int packed_warp_size = 32;
constexpr int tile_words = packed_warp_size + 2;

using PixelWord = std::uint32_t;

__device__ __forceinline__ PixelWord LoadWord(const unsigned char* input,
                                              unsigned int width,
                                              unsigned int height,
                                              unsigned int x, unsigned int y) {
  if (x >= width || y >= height) {
    return 0;
  }
  const unsigned int index = y * width + x;
  // cudaMalloc gives an aligned base. Check each row separately.
  if (width - x >= 4 && (index & 3U) == 0) {
    return *reinterpret_cast<const PixelWord*>(input + index);
  }
  PixelWord word = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (static_cast<unsigned int>(i) < width - x) {
      word |= static_cast<PixelWord>(input[index + i]) << (8 * i);
    }
  }
  return word;
}

__device__ __forceinline__ void StoreWord(unsigned char* output,
                                          unsigned int width, unsigned int x,
                                          unsigned int y, PixelWord word) {
  const unsigned int index = y * width + x;
  if (width - x >= 4 && (index & 3U) == 0) {
    *reinterpret_cast<PixelWord*>(output + index) = word;
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (static_cast<unsigned int>(i) < width - x) {
        output[index + i] = static_cast<unsigned char>(word >> (8 * i));
      }
    }
  }
}

__device__ __forceinline__ PixelWord LoadSide(const unsigned char* input,
                                              unsigned int width,
                                              unsigned int height,
                                              unsigned int x, unsigned int y) {
  return x < width && y < height ? input[y * width + x] : 0;
}

// Load the center, two halo rows, and the side halo including corners.
// Unlike a generic loop over all pixels, the common path is one aligned
// word per thread. Only a small subset of threads loads the halo.
template <int B>
__device__ __forceinline__ void LoadPackedTile(
    const unsigned char* input, unsigned int width, unsigned int height,
    PixelWord* tile, unsigned int origin_x, unsigned int origin_y, int tid) {
  constexpr int rows = B * B / packed_warp_size;
  constexpr int side_start = 2 * packed_warp_size;
  constexpr int halo_count = side_start + 2 * (rows + 2);
  const int lane = tid % packed_warp_size;
  const int warp = tid / packed_warp_size;

  tile[(warp + 1) * tile_words + lane + 1] =
      LoadWord(input, width, height, origin_x + 4 * lane, origin_y + warp);

  // A single linear halo enumeration handles even B=8: 72 halo items
  // for 64 threads. Unsigned underflow at the left/top means out of bounds.
#pragma unroll
  for (int i = tid; i < halo_count; i += B * B) {
    if (i < side_start) {
      const int col = i % packed_warp_size;
      const int row = i < packed_warp_size ? 0 : rows + 1;
      tile[row * tile_words + col + 1] = LoadWord(
          input, width, height, origin_x + 4 * col, origin_y + row - 1U);
    } else {
      const int side = i - side_start;
      const int row = side / 2;
      const bool right = (side & 1) != 0;
      const unsigned int x =
          right ? origin_x + 4 * packed_warp_size : origin_x - 1U;
      const PixelWord p =
          LoadSide(input, width, height, x, origin_y + row - 1U);
      tile[row * tile_words + (right ? tile_words - 1 : 0)] =
          right ? p : p << 24;
    }
  }
}

struct PackedRow {
  PixelWord center;
  PixelWord left;
  PixelWord right;
};

__device__ __forceinline__ PackedRow ReadPackedRow(const PixelWord* p) {
  return {p[1], p[0] >> 24, p[2] & 255U};
}

// I=0 is the left halo byte; I=1..4 are the four center bytes;
// I=5 is the right halo byte. All shifts are known at compile time.
template <int I>
__device__ __forceinline__ int ByteAt(PackedRow row) {
  if constexpr (I == 0) {
    return row.left;
  } else if constexpr (I == 5) {
    return row.right;
  } else {
    return (row.center >> (8 * (I - 1))) & 255U;
  }
}

template <int I>
__device__ __forceinline__ unsigned char DirectPixel(PackedRow top,
                                                     PackedRow middle,
                                                     PackedRow bottom) {
  return MakeSobelPixel(ByteAt<I>(top), ByteAt<I + 1>(top), ByteAt<I + 2>(top),
                        ByteAt<I>(middle), ByteAt<I + 2>(middle),
                        ByteAt<I>(bottom), ByteAt<I + 1>(bottom),
                        ByteAt<I + 2>(bottom));
}

struct ColumnTerms {
  int sum;
  int diff;
};

template <int I>
__device__ __forceinline__ ColumnTerms MakeColumn(PackedRow top,
                                                  PackedRow middle,
                                                  PackedRow bottom) {
  const int t = ByteAt<I>(top);
  const int b = ByteAt<I>(bottom);
  return {t + 2 * ByteAt<I>(middle) + b, b - t};
}

__device__ __forceinline__ unsigned char FromColumns(ColumnTerms left,
                                                     ColumnTerms center,
                                                     ColumnTerms right) {
  return MakeSobelMagnitude(right.sum - left.sum,
                            left.diff + 2 * center.diff + right.diff);
}

template <bool Optimized>
__device__ __forceinline__ PixelWord ComputeFour(PackedRow top,
                                                 PackedRow middle,
                                                 PackedRow bottom) {
  unsigned char p0, p1, p2, p3;
  if constexpr (Optimized) {
    // Separable Sobel: reuse vertical sums and differences instead of
    // recomputing them for each of the four overlapping 3x3 windows.
    const auto c0 = MakeColumn<0>(top, middle, bottom);
    const auto c1 = MakeColumn<1>(top, middle, bottom);
    const auto c2 = MakeColumn<2>(top, middle, bottom);
    const auto c3 = MakeColumn<3>(top, middle, bottom);
    const auto c4 = MakeColumn<4>(top, middle, bottom);
    const auto c5 = MakeColumn<5>(top, middle, bottom);
    p0 = FromColumns(c0, c1, c2);
    p1 = FromColumns(c1, c2, c3);
    p2 = FromColumns(c2, c3, c4);
    p3 = FromColumns(c3, c4, c5);
  } else {
    p0 = DirectPixel<0>(top, middle, bottom);
    p1 = DirectPixel<1>(top, middle, bottom);
    p2 = DirectPixel<2>(top, middle, bottom);
    p3 = DirectPixel<3>(top, middle, bottom);
  }
  return static_cast<PixelWord>(p0) | (static_cast<PixelWord>(p1) << 8) |
         (static_cast<PixelWord>(p2) << 16) |
         (static_cast<PixelWord>(p3) << 24);
}

template <bool Optimized>
__device__ __forceinline__ void FinishPackedTile(
    unsigned char* output, unsigned int width, unsigned int height,
    const PixelWord* tile, unsigned int origin_x, unsigned int origin_y,
    int tid) {
  const int lane = tid % packed_warp_size;
  const int warp = tid / packed_warp_size;
  const unsigned int x = origin_x + 4 * lane;
  const unsigned int y = origin_y + warp;
  if (x >= width || y >= height) {
    return;
  }

  PixelWord result = 0;
  if (width >= 3 && y > 0 && y + 1 < height) {
    const auto top = ReadPackedRow(tile + warp * tile_words + lane);
    const auto middle = ReadPackedRow(tile + (warp + 1) * tile_words + lane);
    const auto bottom = ReadPackedRow(tile + (warp + 2) * tile_words + lane);
    result = ComputeFour<Optimized>(top, middle, bottom);
    // Zero the left/right image border and unused bytes of a partial word.
    // Most groups are entirely interior and skip this branch.
    if (x == 0) {
      result &= 0xFFFFFF00U;
    }
    if (width - x <= 4) {
      const unsigned int interior = width - x - 1;
      result &= (1U << (8 * interior)) - 1U;
    }
  }
  StoreWord(output, width, x, y, result);
}

template <int B>
__global__ void __launch_bounds__(B* B)
    SobelSharedKernel(const unsigned char* input, unsigned char* output,
                      int width, int height) {
  extern __shared__ PixelWord tile[];
  const int tid = threadIdx.y * B + threadIdx.x;
  const unsigned int ox = blockIdx.x * (packed_warp_size * pixels_per_thread);
  const unsigned int oy = blockIdx.y * (B * B / packed_warp_size);
  LoadPackedTile<B>(input, width, height, tile, ox, oy, tid);
  __syncthreads();
  FinishPackedTile<false>(output, width, height, tile, ox, oy, tid);
}

template <int B>
__global__ void __launch_bounds__(B* B)
    SobelSharedOptimizedKernel(const unsigned char* input,
                               unsigned char* output, int width, int height) {
  __shared__ PixelWord tile[(B * B / packed_warp_size + 2) * tile_words];
  const int tid = threadIdx.y * B + threadIdx.x;
  const unsigned int ox = blockIdx.x * (packed_warp_size * pixels_per_thread);
  const unsigned int oy = blockIdx.y * (B * B / packed_warp_size);
  LoadPackedTile<B>(input, width, height, tile, ox, oy, tid);
  __syncthreads();
  FinishPackedTile<true>(output, width, height, tile, ox, oy, tid);
}

template <int B>
void LaunchPackedKernel(const unsigned char* input, unsigned char* output,
                        int width, int height, dim3 grid,
                        std::size_t shared_bytes, bool optimized) {
  dim3 block(B, B);
  if (optimized) {
    SobelSharedOptimizedKernel<B>
        <<<grid, block>>>(input, output, width, height);
  } else {
    SobelSharedKernel<B>
        <<<grid, block, shared_bytes>>>(input, output, width, height);
  }
  CheckCuda(cudaGetLastError(),
            optimized ? "SobelSharedOptimizedKernel" : "SobelSharedKernel");
}

double Median(std::vector<float> values) {
  std::sort(values.begin(), values.end());
  std::size_t middle = values.size() / 2;
  if (values.size() % 2 == 0) {
    return (static_cast<double>(values[middle - 1]) + values[middle]) / 2.0;
  }
  return values[middle];
}

template <typename Function>
double Benchmark(Function function, int repeat) {
  constexpr int warmup_launches = 5;
  constexpr int launches_per_sample = 20;
  for (int i = 0; i < warmup_launches; ++i) {
    function();
  }
  CheckCuda(cudaDeviceSynchronize(), "warmup synchronization");

  cudaEvent_t start;
  cudaEvent_t stop;
  CheckCuda(cudaEventCreate(&start), "cudaEventCreate start");
  CheckCuda(cudaEventCreate(&stop), "cudaEventCreate stop");

  std::vector<float> times;
  times.reserve(repeat);
  for (int i = 0; i < repeat; ++i) {
    CheckCuda(cudaEventRecord(start), "cudaEventRecord start");
    for (int j = 0; j < launches_per_sample; ++j) {
      function();
    }
    CheckCuda(cudaEventRecord(stop), "cudaEventRecord stop");
    CheckCuda(cudaEventSynchronize(stop), "cudaEventSynchronize");

    float milliseconds = 0.0f;
    CheckCuda(cudaEventElapsedTime(&milliseconds, start, stop),
              "cudaEventElapsedTime");
    times.push_back(milliseconds / launches_per_sample);
  }

  CheckCuda(cudaEventDestroy(start), "cudaEventDestroy start");
  CheckCuda(cudaEventDestroy(stop), "cudaEventDestroy stop");
  return Median(times);
}

void AllocateDeviceBuffers(DeviceBuffers* device, std::size_t image_size) {
  CheckCuda(cudaMalloc(&device->input, image_size), "cudaMalloc input");
  CheckCuda(cudaMalloc(&device->global, image_size), "cudaMalloc global");
  CheckCuda(cudaMalloc(&device->shared, image_size), "cudaMalloc shared");
  CheckCuda(cudaMalloc(&device->shared_opt, image_size),
            "cudaMalloc shared_opt");
}

void FreeDeviceBuffers(DeviceBuffers* device) {
  CheckCuda(cudaFree(device->input), "cudaFree input");
  CheckCuda(cudaFree(device->global), "cudaFree global");
  CheckCuda(cudaFree(device->shared), "cudaFree shared");
  CheckCuda(cudaFree(device->shared_opt), "cudaFree shared_opt");
}

float CopyInputToDevice(const std::vector<unsigned char>& host_gray,
                        std::size_t image_size, unsigned char* device_input) {
  cudaEvent_t start;
  cudaEvent_t stop;
  CheckCuda(cudaEventCreate(&start), "cudaEventCreate H2D start");
  CheckCuda(cudaEventCreate(&stop), "cudaEventCreate H2D stop");
  CheckCuda(cudaEventRecord(start), "record H2D start");
  CheckCuda(cudaMemcpy(device_input, host_gray.data(), image_size,
                       cudaMemcpyHostToDevice),
            "copy grayscale H2D");
  CheckCuda(cudaEventRecord(stop), "record H2D stop");
  CheckCuda(cudaEventSynchronize(stop), "sync H2D");

  float milliseconds = 0.0f;
  CheckCuda(cudaEventElapsedTime(&milliseconds, start, stop), "H2D time");
  CheckCuda(cudaEventDestroy(start), "destroy H2D start");
  CheckCuda(cudaEventDestroy(stop), "destroy H2D stop");
  return milliseconds;
}

KernelTimings RunKernels(const Options& options, const DeviceBuffers& device,
                         int width, int height, std::size_t* shared_bytes,
                         std::size_t* shared_opt_bytes) {
  const int warp_count = options.block * options.block / packed_warp_size;
  dim3 block(options.block, options.block);
  dim3 grid((width - 1) / packed_warp_size + 1, (height - 1) / warp_count + 1);
  dim3 packed_grid((width - 1) / (packed_warp_size * pixels_per_thread) + 1,
                   grid.y);
  *shared_bytes = tile_words * (warp_count + 2) * sizeof(PixelWord);
  *shared_opt_bytes = *shared_bytes;

  auto global_launch = [&]() {
    SobelGlobalKernel<<<grid, block>>>(device.input, device.global, width,
                                       height);
    CheckCuda(cudaGetLastError(), "SobelGlobalKernel");
  };
  auto launch_packed = [&](bool optimized) {
    auto* output = optimized ? device.shared_opt : device.shared;
    if (options.block == 8) {
      LaunchPackedKernel<8>(device.input, output, width, height, packed_grid,
                            *shared_bytes, optimized);
    } else if (options.block == 16) {
      LaunchPackedKernel<16>(device.input, output, width, height, packed_grid,
                             *shared_bytes, optimized);
    } else {
      LaunchPackedKernel<32>(device.input, output, width, height, packed_grid,
                             *shared_bytes, optimized);
    }
  };
  auto shared_launch = [&]() { launch_packed(false); };
  auto shared_opt_launch = [&]() { launch_packed(true); };

  KernelTimings timings;
  timings.global = Benchmark(global_launch, options.repeat);
  timings.shared = Benchmark(shared_launch, options.repeat);
  timings.shared_opt = Benchmark(shared_opt_launch, options.repeat);
  return timings;
}

void CopyDeviceOutputs(const DeviceBuffers& device, std::size_t image_size,
                       std::vector<unsigned char>* global_output,
                       std::vector<unsigned char>* shared_output,
                       std::vector<unsigned char>* shared_opt_output) {
  global_output->resize(image_size);
  shared_output->resize(image_size);
  shared_opt_output->resize(image_size);
  CheckCuda(cudaMemcpy(global_output->data(), device.global, image_size,
                       cudaMemcpyDeviceToHost),
            "copy global output D2H");
  CheckCuda(cudaMemcpy(shared_output->data(), device.shared, image_size,
                       cudaMemcpyDeviceToHost),
            "copy shared output D2H");
  CheckCuda(cudaMemcpy(shared_opt_output->data(), device.shared_opt, image_size,
                       cudaMemcpyDeviceToHost),
            "copy shared_opt output D2H");
}

ValidationResults CompareOutputs(
    const std::vector<unsigned char>& global_output,
    const std::vector<unsigned char>& shared_output,
    const std::vector<unsigned char>& shared_opt_output) {
  ValidationResults result;
  for (std::size_t i = 0; i < global_output.size(); ++i) {
    int shared_error = std::abs(static_cast<int>(global_output[i]) -
                                static_cast<int>(shared_output[i]));
    int shared_opt_error = std::abs(static_cast<int>(global_output[i]) -
                                    static_cast<int>(shared_opt_output[i]));
    if (shared_error != 0) {
      ++result.shared_mismatches;
    }
    if (shared_opt_error != 0) {
      ++result.shared_opt_mismatches;
    }
    result.shared_max_error = std::max(result.shared_max_error, shared_error);
    result.shared_opt_max_error =
        std::max(result.shared_opt_max_error, shared_opt_error);
  }
  return result;
}

const unsigned char* SelectDeviceOutput(const Options& options,
                                        const DeviceBuffers& device) {
  if (options.mode == "shared") {
    return device.shared;
  }
  if (options.mode == "shared_opt") {
    return device.shared_opt;
  }
  return device.global;
}

float CopySelectedOutput(const unsigned char* selected_device,
                         std::size_t image_size,
                         std::vector<unsigned char>* selected) {
  selected->resize(image_size);
  cudaEvent_t start;
  cudaEvent_t stop;
  CheckCuda(cudaEventCreate(&start), "cudaEventCreate D2H start");
  CheckCuda(cudaEventCreate(&stop), "cudaEventCreate D2H stop");
  CheckCuda(cudaEventRecord(start), "record D2H start");
  CheckCuda(cudaMemcpy(selected->data(), selected_device, image_size,
                       cudaMemcpyDeviceToHost),
            "copy selected output D2H");
  CheckCuda(cudaEventRecord(stop), "record D2H stop");
  CheckCuda(cudaEventSynchronize(stop), "sync D2H");

  float milliseconds = 0.0f;
  CheckCuda(cudaEventElapsedTime(&milliseconds, start, stop), "D2H time");
  CheckCuda(cudaEventDestroy(start), "destroy D2H start");
  CheckCuda(cudaEventDestroy(stop), "destroy D2H stop");
  return milliseconds;
}

void PrintResults(const Options& options, int width, int height, float h2d_ms,
                  const KernelTimings& kernel_ms, float d2h_ms,
                  std::size_t shared_bytes, std::size_t shared_opt_bytes,
                  const ValidationResults& validation) {
  std::cout << std::fixed << std::setprecision(4) << "Image: " << width << " x "
            << height << '\n'
            << "Mode written: " << options.mode << '\n'
            << "Block: " << options.block << " x " << options.block << '\n'
            << "Global logical output tile: 32 x "
            << (options.block * options.block / 32) << '\n'
            << "Shared logical output tile: 128 x "
            << (options.block * options.block / 32) << '\n'
            << "Warmup: 5, launches/sample: 20, samples: " << options.repeat
            << '\n'
            << "H2D grayscale: " << h2d_ms << " ms\n"
            << "Global kernel: " << kernel_ms.global << " ms\n"
            << "Shared kernel: " << kernel_ms.shared << " ms\n"
            << "Shared optimized kernel: " << kernel_ms.shared_opt << " ms\n"
            << "D2H selected output: " << d2h_ms << " ms\n"
            << "PNG reading, grayscale conversion and PNG writing are "
               "excluded.\n"
            << "Shared memory per block (shared): " << shared_bytes
            << " bytes\n"
            << "Shared memory per block (shared_opt): " << shared_opt_bytes
            << " bytes\n"
            << "Global/shared comparison: mismatched pixels="
            << validation.shared_mismatches
            << ", max error=" << validation.shared_max_error << '\n'
            << "Global/shared_opt comparison: mismatched pixels="
            << validation.shared_opt_mismatches
            << ", max error=" << validation.shared_opt_max_error << '\n'
            << "Validation: OK\n";
}

int RunSubmission(const Options& options) {
  int width = 0;
  int height = 0;
  std::vector<unsigned char> host_gray;
  ReadPngGray(options.input, &width, &height, &host_gray);
  if (!options.gray_output.empty()) {
    WritePngGray(options.gray_output, width, height, host_gray);
  }

  const std::size_t image_size = static_cast<std::size_t>(width) * height;
  DeviceBuffers device;
  AllocateDeviceBuffers(&device, image_size);
  float h2d_ms = CopyInputToDevice(host_gray, image_size, device.input);

  std::size_t shared_bytes = 0;
  std::size_t shared_opt_bytes = 0;
  KernelTimings kernel_ms = RunKernels(options, device, width, height,
                                       &shared_bytes, &shared_opt_bytes);

  std::vector<unsigned char> global_output;
  std::vector<unsigned char> shared_output;
  std::vector<unsigned char> shared_opt_output;
  CopyDeviceOutputs(device, image_size, &global_output, &shared_output,
                    &shared_opt_output);
  ValidationResults validation =
      CompareOutputs(global_output, shared_output, shared_opt_output);

  if (validation.shared_mismatches != 0 ||
      validation.shared_opt_mismatches != 0) {
    std::cerr << "Global/shared mismatch: " << validation.shared_mismatches
              << " pixels, max error " << validation.shared_max_error << '\n';
    std::cerr << "Global/shared_opt mismatch: "
              << validation.shared_opt_mismatches << " pixels, max error "
              << validation.shared_opt_max_error << '\n';
    FreeDeviceBuffers(&device);
    return 1;
  }

  std::vector<unsigned char> selected;
  float d2h_ms = CopySelectedOutput(SelectDeviceOutput(options, device),
                                    image_size, &selected);
  WritePngGray(options.output, width, height, selected);
  PrintResults(options, width, height, h2d_ms, kernel_ms, d2h_ms, shared_bytes,
               shared_opt_bytes, validation);
  FreeDeviceBuffers(&device);
  return 0;
}

int main(int argc, char** argv) {
  Options options = ParseOptions(argc, argv);
  if (options.help) {
    PrintHelp();
    return 0;
  }
  if (!ValidOptions(options)) {
    return 2;
  }
  return RunSubmission(options);
}
